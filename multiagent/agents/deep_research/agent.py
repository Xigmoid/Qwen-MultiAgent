# Copyright 2023 The Qwen team, Alibaba Group. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A DeepResearch agent that plans, searches, reads, verifies and reports.

The agent is built on top of `Assistant` and uses the following tools:
- `web_search`: search the web and keep result URLs (Serper, or a Bing RSS fallback).
- `read_webpage`: fetch a web page and return readable text (HTML/TXT/PDF).
- `search_local_docs`: retrieve relevant passages from user-provided files.
- `research_notes`: keep the research plan, evidence and open questions.

Set `SERPER_API_KEY` for reliable web search (a rate-limited Bing RSS fallback works without it).
LLM URL/model/key and the tool-call budget are read from the repository-level
`config.json` (optional secrets from `config.local.json`). Set `QWEN_AGENT_CONFIG`
to use a different config file, or `QWEN_AGENT_MAX_LLM_CALL_PER_RUN` to override
the configured call budget.

Run it through the unified CLI:
    python -m multiagent run deep_research "your research question"
    python -m multiagent chat deep_research
"""

import ipaddress
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from html import unescape
from html.parser import HTMLParser
from typing import List, Optional, Union
from urllib.parse import unquote, urlparse

import requests

from qwen_agent.agents import Assistant
from qwen_agent.agents.assistant import get_current_date_str
from qwen_agent.llm import BaseChatModel
from qwen_agent.tools.base import BaseTool, BaseToolWithFileAccess
from qwen_agent.tools.simple_doc_parser import PARSER_SUPPORTED_FILE_TYPES
from qwen_agent.utils.llm_config import get_agent_config, get_llm_config, load_config
from qwen_agent.utils.utils import get_file_type

from .prompts import DEEP_RESEARCH_SYSTEM_PROMPT
from multiagent.registry import register_agent

SERPER_URL = 'https://google.serper.dev/search'
BING_RSS_URL = 'https://cn.bing.com/search'
BING_MIN_INTERVAL_SECONDS = 1.0
DEFAULT_MAX_PAGE_CHARS = 12000
MAX_PAGE_CHARS = 30000
HTTP_HEADERS = {
    'User-Agent': ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                   'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36'),
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
}

def _with_rag_hint(message: str, error: Exception) -> str:
    if 'qwen-agent[rag]' in str(error):
        return message
    return message + ' Install the RAG dependencies with `pip install -r requirements-rag.txt` if needed.'


class _HTMLTextExtractor(HTMLParser):

    _BLOCK_TAGS = {'address', 'article', 'aside', 'blockquote', 'br', 'dd', 'div', 'dl', 'dt', 'fieldset', 'figcaption',
                   'figure', 'footer', 'form', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'li', 'main', 'nav',
                   'ol', 'p', 'pre', 'section', 'table', 'td', 'th', 'tr', 'ul'}
    _SKIP_TAGS = {
        'script', 'style', 'noscript', 'svg', 'template', 'nav', 'footer', 'aside', 'textarea', 'iframe',
        'canvas', 'button', 'select', 'dialog'
    }
    _VOID_TAGS = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source',
                  'track', 'wbr'}
    _SKIP_ATTR_RE = re.compile(r'(?:^|[\s_-])(nav|navigation|navbar|sidebar|menu|breadcrumb|footer|copyright|'
                               r'advert|advertisement|ads?|banner|toc|table-of-contents|share|social|comment|'
                               r'contentinfo)(?:$|[\s_-])', re.I)

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_stack: List[str] = []
        self._parts: List[str] = []

    def _should_skip(self, attrs) -> bool:
        marker = ' '.join(str(v) for k, v in attrs if k in ('class', 'id', 'role') and v)
        return bool(marker and self._SKIP_ATTR_RE.search(marker))

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if self._skip_stack:
            if tag not in self._VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in self._SKIP_TAGS or self._should_skip(attrs):
            if tag not in self._VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag in self._BLOCK_TAGS:
            self._parts.append('\n')

    def handle_startendtag(self, tag, attrs):
        if not self._skip_stack and tag.lower() in self._BLOCK_TAGS:
            self._parts.append('\n')

    def handle_endtag(self, tag):
        tag = tag.lower()
        if self._skip_stack:
            if tag == self._skip_stack[-1]:
                self._skip_stack.pop()
            return
        if tag in self._BLOCK_TAGS:
            self._parts.append('\n')

    def handle_data(self, data):
        if not self._skip_stack:
            text = ' '.join(data.split())
            if text:
                self._parts.append(text + ' ')

    def get_text(self) -> str:
        text = ''.join(self._parts)
        text = re.sub(r'[ \t\r\f\v]+', ' ', text)
        text = re.sub(r' *\n *', '\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()


def _file_url_to_path(file: str) -> str:
    if file.startswith('file://'):
        parsed = urlparse(file)
        if parsed.netloc in ('', 'localhost'):
            return unquote(parsed.path)
    return file


def _is_public_http_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ('localhost', 'localhost.localdomain', '0.0.0.0', '::1'):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
                or ip.is_unspecified)


def _flatten_pdf_text(url: str) -> str:
    from qwen_agent.tools.simple_doc_parser import SimpleDocParser, get_plain_doc
    doc = SimpleDocParser().call({'url': url})
    return get_plain_doc(doc) if isinstance(doc, list) else doc


def _strip_html_tags(text: str) -> str:
    text = re.sub(r'<[^>]+>', ' ', text or '')
    return re.sub(r'\s+', ' ', unescape(text)).strip()


def _bing_rss_search(query: str, num_results: int, timeout: int = 30) -> List[dict]:
    headers = dict(HTTP_HEADERS)
    headers['Accept'] = 'application/rss+xml, application/xml;q=0.9, */*;q=0.8'
    response = requests.get(BING_RSS_URL,
                            params={'q': query, 'format': 'rss', 'count': num_results},
                            headers=headers,
                            timeout=timeout)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    results = []
    for item in root.iter('item'):
        url = (item.findtext('link') or '').strip()
        if not url.startswith(('http://', 'https://')):
            continue
        if (urlparse(url).netloc or '').lower().endswith('bing.com'):
            continue
        results.append({
            'title': _strip_html_tags(item.findtext('title') or ''),
            'url': url,
            'snippet': _strip_html_tags(item.findtext('description') or '')[:500],
            'date': _strip_html_tags(item.findtext('pubDate') or ''),
            'provider': 'bing_rss',
        })
        if len(results) >= num_results:
            break
    return results


class WebSearch(BaseTool):
    """Web search that keeps URLs, unlike the built-in `web_search`."""

    name = 'web_search'
    description = ('Search the public web (Serper when configured, otherwise a Bing RSS fallback). '
                   'Returns a JSON list of results with title, url, snippet and date. '
                   'Use read_webpage with a result url to read the full page.')
    _cache = {}
    _last_bing_call = 0.0
    parameters = {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': 'Search query. Concrete keywords work best; Chinese and English are both supported.',
            },
            'num_results': {
                'type': 'integer',
                'description': 'Number of results to return, default 8, max 20.',
                'minimum': 1,
                'maximum': 20,
            },
        },
        'required': ['query'],
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        params = self._verify_json_format_args(params)
        query = params['query'].strip()
        if not query:
            return 'Web search failed: `query` must not be empty.'
        num_results = min(max(int(params.get('num_results', 8) or 8), 1), 20)
        api_key = os.getenv('SERPER_API_KEY', '')
        cache_key = (query.lower(), num_results, bool(api_key))
        if cache_key in self._cache:
            return self._cache[cache_key]

        errors = []
        if api_key:
            headers = {'Content-Type': 'application/json', 'X-API-KEY': api_key}
            payload = {'q': query, 'num': num_results}
            try:
                response = requests.post(os.getenv('SERPER_URL', SERPER_URL),
                                         json=payload,
                                         headers=headers,
                                         timeout=30)
                response.raise_for_status()
                data = response.json()
                results = []
                for item in data.get('organic', [])[:num_results]:
                    results.append({
                        'title': item.get('title', ''),
                        'url': item.get('link', ''),
                        'snippet': item.get('snippet', ''),
                        'date': item.get('date', ''),
                        'provider': 'serper',
                    })
                if results:
                    output = json.dumps(results, ensure_ascii=False, indent=2)
                    self._cache[cache_key] = output
                    return output
                errors.append('Serper returned no results')
            except Exception as ex:
                errors.append(f'Serper failed: {ex}')
        else:
            errors.append('SERPER_API_KEY is not set')

        wait = BING_MIN_INTERVAL_SECONDS - (time.monotonic() - WebSearch._last_bing_call)
        if wait > 0:
            time.sleep(wait)
        WebSearch._last_bing_call = time.monotonic()
        try:
            results = _bing_rss_search(query=query, num_results=num_results)
        except Exception as ex:
            errors.append(f'Bing RSS fallback failed: {ex}')
            return f'Web search failed for query `{query}`. ' + '; '.join(errors)
        if not results:
            errors.append('Bing RSS returned no results')
            return (f'No web results found for query `{query}`. ' + '; '.join(errors) +
                    '. Try broader or different keywords.')
        output = json.dumps(results, ensure_ascii=False, indent=2)
        self._cache[cache_key] = output
        return output


class ReadWebpage(BaseTool):

    name = 'read_webpage'
    description = ('Open a URL and return its readable main text. Supports HTML, plain text and PDF. '
                   'For long pages, call again with `start` to read the next part.')
    parameters = {
        'type': 'object',
        'properties': {
            'url': {
                'type': 'string',
                'description': 'The http(s) URL to read.',
            },
            'start': {
                'type': 'integer',
                'description': 'Character offset to start from, default 0. Use it to continue reading a long page.',
                'minimum': 0,
            },
            'max_chars': {
                'type': 'integer',
                'description': f'Maximum characters to return, default {DEFAULT_MAX_PAGE_CHARS}, max {MAX_PAGE_CHARS}.',
                'minimum': 1000,
                'maximum': MAX_PAGE_CHARS,
            },
        },
        'required': ['url'],
    }

    def call(self, params: Union[str, dict], **kwargs) -> str:
        params = self._verify_json_format_args(params)
        url = params['url'].strip()
        if not _is_public_http_url(url):
            return f'Refused to read `{url}`: only public http(s) URLs are supported.'
        start = max(int(params.get('start', 0) or 0), 0)
        max_chars = int(params.get('max_chars', DEFAULT_MAX_PAGE_CHARS) or DEFAULT_MAX_PAGE_CHARS)
        max_chars = min(max(max_chars, 1000), MAX_PAGE_CHARS)

        is_pdf = url.lower().split('?')[0].endswith('.pdf')
        final_url = url
        text = ''
        if is_pdf:
            try:
                text = _flatten_pdf_text(url)
            except Exception as ex:
                return _with_rag_hint(f'Failed to parse PDF `{url}`: {ex}', ex)
        else:
            try:
                response = requests.get(url, headers=HTTP_HEADERS, timeout=30)
                response.raise_for_status()
                final_url = getattr(response, 'url', url) or url
            except Exception as ex:
                return f'Failed to fetch `{url}`: {ex}'
            if not response.encoding or response.encoding.lower() == 'iso-8859-1':
                response.encoding = response.apparent_encoding or 'utf-8'
            content_type = (response.headers.get('Content-Type') or '').lower()
            body = response.text
            if 'pdf' in content_type:
                try:
                    text = _flatten_pdf_text(final_url)
                except Exception as ex:
                    return _with_rag_hint(f'Failed to parse PDF `{final_url}`: {ex}', ex)
            elif ('html' in content_type or 'xml' in content_type
                  or body.lstrip().lower().startswith(('<!doctype html', '<html'))):
                extractor = _HTMLTextExtractor()
                extractor.feed(body)
                text = extractor.get_text()
            else:
                text = body

        if not text.strip():
            return f'No readable text was found at `{final_url}`.'
        total = len(text)
        end = min(start + max_chars, total)
        header = f'URL: {final_url}\nCharacters {start}-{end} of {total}:\n\n'
        if end >= total:
            footer = ''
        else:
            footer = f'\n\n[Content truncated at {end}. Call read_webpage with start={end} to continue.]'
        return header + text[start:end] + footer


class SearchLocalDocs(BaseToolWithFileAccess):
    """Retrieve relevant passages from the files attached to the conversation."""

    name = 'search_local_docs'
    description = ('Retrieve relevant passages from the user-provided local files '
                   '(PDF/Word/PPT/TXT/HTML/CSV/Excel).')
    parameters = {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': 'Keywords to search for. Including both Chinese and English terms improves recall.',
            },
        },
        'required': ['query'],
    }

    def call(self, params: Union[str, dict], files: Optional[List[str]] = None, **kwargs) -> str:
        params = self._verify_json_format_args(params)
        supported_files = []
        for f in (files or []):
            f = _file_url_to_path(f)
            if get_file_type(f) in PARSER_SUPPORTED_FILE_TYPES:
                supported_files.append(f)
        if not supported_files:
            return 'No supported local files were found. Ask the user to upload PDF/Word/PPT/TXT/HTML/CSV/Excel files.'
        try:
            from qwen_agent.tools.retrieval import Retrieval
            results = Retrieval().call({'query': params['query'], 'files': supported_files})
        except Exception as ex:
            return _with_rag_hint(f'Local document retrieval failed: {ex}', ex)
        if not results:
            return 'No relevant passages were found in the local files.'
        sections = []
        for doc in results:
            text = '\n\n'.join(doc.get('text', []))
            sections.append(f'### {doc.get("url", "")}\n{text}')
        return '\n\n'.join(sections)


class ResearchNotes(BaseTool):

    name = 'research_notes'
    description = ('Manage the research notebook. Save the research plan, verified findings, data points and '
                   'open questions together with their sources, then review them before writing the report. '
                   'Actions: add, list, read, clear.')
    parameters = {
        'type': 'object',
        'properties': {
            'action': {
                'type': 'string',
                'enum': ['add', 'list', 'read', 'clear'],
                'description': 'The notebook operation to perform.',
            },
            'content': {
                'type': 'string',
                'description': 'Note content. Required for action=add.',
            },
            'source': {
                'type': 'string',
                'description': 'Source URL, title or file name for action=add.',
            },
            'note_id': {
                'type': 'integer',
                'description': 'Note id. Required for action=read.',
            },
        },
        'required': ['action'],
    }

    def __init__(self, cfg: Optional[dict] = None):
        super().__init__(cfg)
        self._notes: List[dict] = []

    def call(self, params: Union[str, dict], **kwargs) -> str:
        params = self._verify_json_format_args(params)
        action = params['action']
        if action == 'add':
            content = (params.get('content') or '').strip()
            if not content:
                return '`content` is required for action=add.'
            note = {
                'id': len(self._notes) + 1,
                'source': (params.get('source') or '').strip(),
                'content': content,
            }
            self._notes.append(note)
            return f'Saved note #{note["id"]} (total {len(self._notes)} notes).'
        if action == 'list':
            if not self._notes:
                return 'The research notebook is empty.'
            return json.dumps([{
                'id': note['id'],
                'source': note['source'],
                'preview': note['content'][:240],
            } for note in self._notes], ensure_ascii=False, indent=2)
        if action == 'read':
            note_id = params.get('note_id')
            if note_id is None:
                return '`note_id` is required for action=read.'
            try:
                note_id = int(note_id)
            except (TypeError, ValueError):
                return f'`note_id` must be an integer, got {note_id!r}.'
            for note in self._notes:
                if note['id'] == note_id:
                    return json.dumps(note, ensure_ascii=False, indent=2)
            return f'Note #{note_id} was not found.'
        if action == 'clear':
            self._notes.clear()
            return 'The research notebook was cleared.'
        return f'Unknown action: {action}'


DEEP_RESEARCH_TOOLS = ('web_search', 'read_webpage', 'search_local_docs', 'research_notes')


class DeepResearchAgent(Assistant):
    """An assistant that plans, searches, verifies and writes cited reports."""

    def __init__(self,
                 llm: Optional[Union[dict, BaseChatModel]] = None,
                 files: Optional[List[str]] = None,
                 **kwargs):
        kwargs.setdefault('name', 'DeepResearch')
        kwargs.setdefault('description',
                          'Deep research agent with web search, page reading, local retrieval and notes.')
        super().__init__(
            function_list=[WebSearch(), ReadWebpage(), SearchLocalDocs(), ResearchNotes()],
            llm=llm,
            system_message=DEEP_RESEARCH_SYSTEM_PROMPT.replace(
                '{current_date}', get_current_date_str(lang='zh', hours_from_utc=8)),
            files=files,
            **kwargs,
        )


@register_agent(
    'deep_research',
    aliases=('dr', 'deepresearch'),
    description='DeepResearch agent: plans, searches the web, reads pages, takes notes and writes cited reports.',
    tools=DEEP_RESEARCH_TOOLS,
)
def build_deep_research_agent(config_path: Optional[str] = None,
                              llm: Optional[Union[dict, BaseChatModel]] = None,
                              max_llm_calls: Optional[int] = None,
                              files: Optional[List[str]] = None) -> DeepResearchAgent:
    """Construct a DeepResearch agent from ``config.json`` (or an explicit LLM config)."""
    if llm is None:
        config = load_config(config_path)
        llm_cfg = get_llm_config(config)
        agent_cfg = get_agent_config(config)
    else:
        llm_cfg = llm
        agent_cfg = {}
    budget = max_llm_calls if max_llm_calls else agent_cfg.get('max_llm_calls')
    if budget is not None and not os.getenv('QWEN_AGENT_MAX_LLM_CALL_PER_RUN'):
        import qwen_agent.agents.fncall_agent as fncall_agent
        fncall_agent.MAX_LLM_CALL_PER_RUN = int(budget)
    if not os.getenv('SERPER_API_KEY'):
        print('Warning: SERPER_API_KEY is not set; web_search will use the Bing RSS fallback, '
              'which may be rate-limited. For reliable search, export SERPER_API_KEY=xxxxxx.')
    return DeepResearchAgent(llm=llm_cfg, files=files)


# Backwards-compatible alias for code that imported the original example script.
init_agent_service = build_deep_research_agent


__all__ = [
    'DEEP_RESEARCH_TOOLS',
    'DeepResearchAgent',
    'ReadWebpage',
    'ResearchNotes',
    'SearchLocalDocs',
    'WebSearch',
    'build_deep_research_agent',
    'init_agent_service',
]
