"""
Tests for BestFirstCrawlingStrategy.score_threshold (issue #1801 fix).

Fixed in commit 3795910 / merged via PR #1804, released in v0.8.5.

Coverage
--------
- URLs scoring below the threshold are skipped (not queued, not crawled).
- URLs scoring exactly at the threshold are kept and crawled.
- The default threshold of ``-inf`` keeps every discovered URL.
- Parity with BFS: BestFirst and BFS produce the same set of crawled URLs
  when given identical topologies, scorers, and thresholds.
- Parity with DFS: same, using DFS.
- stats.urls_skipped is incremented for each below-threshold URL.
- Threshold has no effect when no scorer is provided (score defaults to 0).
- Early stop via max_pages respects the threshold (skipped URLs are never
  counted towards max_pages).
- Both _arun_batch (batch mode) and _arun_stream (stream mode) honour the
  threshold through the same _arun_best_first generator.

No browser, no network: all crawling is driven by FakeCrawler.
"""

import asyncio
import math
from typing import List, Optional, Tuple

import pytest

from crawl4ai import CrawlerRunConfig
from crawl4ai.deep_crawling import (
    BestFirstCrawlingStrategy,
    BFSDeepCrawlStrategy,
    DFSDeepCrawlStrategy,
)
from crawl4ai.deep_crawling.scorers import URLScorer
from crawl4ai.models import CrawlResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ROOT = "https://example.com/"
HIGH = "https://example.com/high"
LOW = "https://example.com/low"
EQUAL = "https://example.com/equal"
UNSCORED = "https://example.com/plain"


def _result(url: str, links: List[str]) -> CrawlResult:
    r = CrawlResult(url=url, html="", success=True)
    r.links = {"internal": [{"href": h} for h in links], "external": []}
    return r


class _PrefixScorer(URLScorer):
    """Return 1.0 for URLs whose path contains 'high', 0.5 for 'equal',
    0.1 for 'low', and 0.0 for everything else."""

    SCORES = {"high": 1.0, "equal": 0.5, "low": 0.1}

    def __init__(self):
        super().__init__(weight=1.0)

    def _calculate_score(self, url: str) -> float:
        for key, val in self.SCORES.items():
            if key in url:
                return val
        return 0.0


class FakeCrawler:
    """Minimal async crawler that returns pre-configured results without a browser."""

    def __init__(self, link_map):
        self.link_map = link_map  # url -> [child urls]
        self.visited: List[str] = []

    def _build_result(self, url: str) -> CrawlResult:
        return _result(url, self.link_map.get(url, []))

    async def arun_many(self, urls, config):
        self.visited.extend(urls)
        results = [self._build_result(u) for u in urls]
        if not config.stream:
            return results

        async def _gen():
            for r in results:
                yield r

        return _gen()


# ---------------------------------------------------------------------------
# Constructor / attribute tests (no crawling required)
# ---------------------------------------------------------------------------

def test_score_threshold_stored():
    strat = BestFirstCrawlingStrategy(max_depth=2, score_threshold=0.3)
    assert strat.score_threshold == 0.3


def test_score_threshold_default_is_negative_infinity():
    strat = BestFirstCrawlingStrategy(max_depth=2)
    assert strat.score_threshold == -math.inf


def test_score_threshold_zero():
    strat = BestFirstCrawlingStrategy(max_depth=2, score_threshold=0.0)
    assert strat.score_threshold == 0.0


# ---------------------------------------------------------------------------
# Core filtering behaviour
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_below_threshold_links_are_not_crawled():
    """Links whose score falls below the threshold must not appear in results."""
    # ROOT -> HIGH (score 1.0) + LOW (score 0.1). Threshold = 0.5.
    # LOW should be skipped; only HIGH should be crawled beyond ROOT.
    link_map = {ROOT: [HIGH, LOW], HIGH: [], LOW: []}
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    strategy = BestFirstCrawlingStrategy(
        max_depth=1,
        url_scorer=scorer,
        score_threshold=0.5,
    )
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    assert LOW not in crawled, "LOW (score 0.1) should be skipped below threshold 0.5"
    assert HIGH in crawled, "HIGH (score 1.0) should be crawled above threshold 0.5"
    assert ROOT in crawled, "Start URL is always crawled"


@pytest.mark.asyncio
async def test_equal_to_threshold_link_is_kept():
    """A URL scoring exactly at the threshold (not strictly below) must be crawled."""
    link_map = {ROOT: [EQUAL, LOW], EQUAL: [], LOW: []}
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    # EQUAL scores 0.5; threshold is exactly 0.5 → should be kept (< check, not <=).
    strategy = BestFirstCrawlingStrategy(
        max_depth=1,
        url_scorer=scorer,
        score_threshold=0.5,
    )
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    assert EQUAL in crawled, "EQUAL (score == threshold) must not be filtered out"
    assert LOW not in crawled, "LOW (score 0.1) is below threshold and must be skipped"


@pytest.mark.asyncio
async def test_default_threshold_keeps_all_links():
    """With the default threshold (-inf), no URL is ever filtered by score."""
    link_map = {ROOT: [HIGH, LOW, EQUAL, UNSCORED], HIGH: [], LOW: [], EQUAL: [], UNSCORED: []}
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    # No explicit score_threshold → default -inf
    strategy = BestFirstCrawlingStrategy(max_depth=1, url_scorer=scorer)
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    for url in (ROOT, HIGH, LOW, EQUAL, UNSCORED):
        assert url in crawled, f"{url} should be crawled when threshold is -inf"


@pytest.mark.asyncio
async def test_threshold_without_scorer_keeps_all_links():
    """When there is no scorer, every URL gets score 0.  A threshold of 0.0 means
    score(url) == 0.0, which is not strictly less than 0.0, so nothing is skipped."""
    link_map = {ROOT: [UNSCORED, HIGH, LOW], UNSCORED: [], HIGH: [], LOW: []}
    crawler = FakeCrawler(link_map)
    # Threshold exactly 0.0, no scorer → score for every URL is 0.0 → no skip.
    strategy = BestFirstCrawlingStrategy(max_depth=1, score_threshold=0.0)
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    assert crawled == {ROOT, UNSCORED, HIGH, LOW}


@pytest.mark.asyncio
async def test_threshold_above_zero_no_scorer_skips_all_links():
    """With no scorer (score always 0.0), a threshold > 0 filters every link."""
    link_map = {ROOT: [UNSCORED, HIGH, LOW], UNSCORED: [], HIGH: [], LOW: []}
    crawler = FakeCrawler(link_map)
    strategy = BestFirstCrawlingStrategy(max_depth=1, score_threshold=0.1)
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    # Only the start URL is crawled; no link passes the threshold.
    assert crawled == {ROOT}


# ---------------------------------------------------------------------------
# stats.urls_skipped accounting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_urls_skipped_stat_incremented_for_each_below_threshold_url():
    link_map = {ROOT: [HIGH, LOW, UNSCORED], HIGH: [], LOW: [], UNSCORED: []}
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    # Threshold 0.5: HIGH passes, LOW (0.1) skipped, UNSCORED (0.0) skipped.
    strategy = BestFirstCrawlingStrategy(
        max_depth=1,
        url_scorer=scorer,
        score_threshold=0.5,
    )
    await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    assert strategy.stats.urls_skipped == 2, (
        f"Expected 2 urls_skipped, got {strategy.stats.urls_skipped}"
    )


# ---------------------------------------------------------------------------
# Interaction with max_pages
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_skipped_urls_do_not_count_towards_max_pages():
    """max_pages counts successful crawls only; below-threshold skips
    should not reduce the budget."""
    # ROOT -> 5 high, 5 low. Threshold 0.5 → only the 5 high ones pass.
    highs = [f"https://example.com/high{i}" for i in range(5)]
    lows = [f"https://example.com/low{i}" for i in range(5)]
    link_map = {ROOT: highs + lows}
    for u in highs + lows:
        link_map[u] = []
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    strategy = BestFirstCrawlingStrategy(
        max_depth=1,
        url_scorer=scorer,
        score_threshold=0.5,
        max_pages=10,  # more than enough for root + 5 highs
    )
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    # All 5 highs must be present; no lows.
    assert len(crawled) == 6  # ROOT + 5 highs
    for url in lows:
        assert url not in crawled


# ---------------------------------------------------------------------------
# Streaming mode
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stream_mode_respects_score_threshold():
    """_arun_stream honours the threshold (same generator as _arun_batch)."""
    link_map = {ROOT: [HIGH, LOW], HIGH: [], LOW: []}
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    strategy = BestFirstCrawlingStrategy(
        max_depth=1,
        url_scorer=scorer,
        score_threshold=0.5,
    )
    config = CrawlerRunConfig(stream=True)
    crawled = set()
    async for result in strategy._arun_stream(ROOT, crawler, config):
        crawled.add(result.url)
    assert LOW not in crawled
    assert HIGH in crawled
    assert ROOT in crawled


# ---------------------------------------------------------------------------
# Multi-level filtering (threshold applied at every depth)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_threshold_applied_at_every_depth():
    """Score filtering must trigger at depth 1 and depth 2, not only depth 1."""
    # Topology: ROOT -> HIGH -> (HIGH-child, LOW-grandchild)
    #                 -> LOW  (filtered at depth 1, so its subtree never seen)
    high_child = "https://example.com/high/child"
    low_grand = "https://example.com/low/grand"
    link_map = {
        ROOT: [HIGH, LOW],
        HIGH: [high_child, low_grand],
        LOW: [UNSCORED],
        high_child: [],
        low_grand: [],
        UNSCORED: [],
    }
    crawler = FakeCrawler(link_map)
    scorer = _PrefixScorer()
    # Threshold 0.5: HIGH (1.0) and high/child (1.0) pass; LOW (0.1), low/grand
    # (0.1), UNSCORED (0.0) are all filtered.
    strategy = BestFirstCrawlingStrategy(
        max_depth=2,
        url_scorer=scorer,
        score_threshold=0.5,
    )
    results = await strategy._arun_batch(ROOT, crawler, CrawlerRunConfig())
    crawled = {r.url for r in results}
    assert LOW not in crawled
    assert low_grand not in crawled
    assert UNSCORED not in crawled
    assert high_child in crawled


# ---------------------------------------------------------------------------
# Parity with BFS
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_bff_and_bfs_crawl_same_urls_with_threshold():
    """Given the same topology, scorer, and threshold, BestFirst and BFS must
    crawl exactly the same set of URLs (order may differ)."""
    urls = [f"https://example.com/high{i}" for i in range(4)] + \
           [f"https://example.com/low{i}" for i in range(4)]
    link_map = {ROOT: urls}
    for u in urls:
        link_map[u] = []

    scorer = _PrefixScorer()
    threshold = 0.5

    # BestFirst
    bff = BestFirstCrawlingStrategy(
        max_depth=1, url_scorer=scorer, score_threshold=threshold
    )
    bff_results = await bff._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())
    bff_urls = {r.url for r in bff_results}

    # BFS
    bfs = BFSDeepCrawlStrategy(
        max_depth=1, url_scorer=scorer, score_threshold=threshold
    )
    bfs_results = await bfs._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())
    bfs_urls = {r.url for r in bfs_results}

    assert bff_urls == bfs_urls, (
        f"BFF and BFS crawled different URL sets.\n"
        f"BFF only: {bff_urls - bfs_urls}\n"
        f"BFS only: {bfs_urls - bff_urls}"
    )


@pytest.mark.asyncio
async def test_bff_and_bfs_both_keep_equal_threshold_urls():
    """Equal-to-threshold parity: both strategies keep them, neither drops them."""
    link_map = {ROOT: [EQUAL, LOW], EQUAL: [], LOW: []}
    scorer = _PrefixScorer()
    threshold = 0.5  # EQUAL scores exactly 0.5

    bff = BestFirstCrawlingStrategy(
        max_depth=1, url_scorer=scorer, score_threshold=threshold
    )
    bfs = BFSDeepCrawlStrategy(
        max_depth=1, url_scorer=scorer, score_threshold=threshold
    )

    bff_urls = {r.url for r in await bff._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}
    bfs_urls = {r.url for r in await bfs._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}

    assert EQUAL in bff_urls, "BFF must keep equal-threshold URL"
    assert EQUAL in bfs_urls, "BFS must keep equal-threshold URL"
    assert LOW not in bff_urls, "BFF must skip below-threshold URL"
    assert LOW not in bfs_urls, "BFS must skip below-threshold URL"


@pytest.mark.asyncio
async def test_bff_and_bfs_default_threshold_keep_all():
    """With the default threshold both strategies keep every URL."""
    all_urls = [HIGH, LOW, EQUAL, UNSCORED]
    link_map = {ROOT: all_urls}
    for u in all_urls:
        link_map[u] = []
    scorer = _PrefixScorer()

    bff = BestFirstCrawlingStrategy(max_depth=1, url_scorer=scorer)
    bfs = BFSDeepCrawlStrategy(max_depth=1, url_scorer=scorer)

    bff_urls = {r.url for r in await bff._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}
    bfs_urls = {r.url for r in await bfs._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}

    assert bff_urls == bfs_urls


# ---------------------------------------------------------------------------
# Parity with DFS
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_bff_and_dfs_crawl_same_urls_with_threshold():
    """BestFirst and DFS must crawl the same set of URLs under a threshold."""
    urls = [f"https://example.com/high{i}" for i in range(3)] + \
           [f"https://example.com/low{i}" for i in range(3)]
    link_map = {ROOT: urls}
    for u in urls:
        link_map[u] = []

    scorer = _PrefixScorer()
    threshold = 0.5

    bff = BestFirstCrawlingStrategy(
        max_depth=1, url_scorer=scorer, score_threshold=threshold
    )
    dfs = DFSDeepCrawlStrategy(
        max_depth=1, url_scorer=scorer, score_threshold=threshold
    )

    bff_urls = {r.url for r in await bff._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}
    dfs_urls = {r.url for r in await dfs._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}

    assert bff_urls == dfs_urls, (
        f"BFF and DFS crawled different URL sets.\n"
        f"BFF only: {bff_urls - dfs_urls}\n"
        f"DFS only: {dfs_urls - bff_urls}"
    )


@pytest.mark.asyncio
async def test_bff_and_dfs_default_threshold_keep_all():
    all_urls = [HIGH, LOW, EQUAL, UNSCORED]
    link_map = {ROOT: all_urls}
    for u in all_urls:
        link_map[u] = []
    scorer = _PrefixScorer()

    bff = BestFirstCrawlingStrategy(max_depth=1, url_scorer=scorer)
    dfs = DFSDeepCrawlStrategy(max_depth=1, url_scorer=scorer)

    bff_urls = {r.url for r in await bff._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}
    dfs_urls = {r.url for r in await dfs._arun_batch(ROOT, FakeCrawler(link_map), CrawlerRunConfig())}

    assert bff_urls == dfs_urls
