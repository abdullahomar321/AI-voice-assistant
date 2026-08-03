import feedparser
from config import RSS_FEEDS, MAX_HEADLINES


def get_headlines() -> tuple[str, str]:
    """
    Returns (display_text, spoken_summary).
    """
    all_headlines = []

    for feed_url in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            source_name = feed.feed.get("title", feed_url)

            for entry in feed.entries[:MAX_HEADLINES]:
                all_headlines.append(f"[{source_name}] {entry.title}")

        except Exception as e:
            all_headlines.append(f"(Couldn't fetch {feed_url}: {e})")

    if not all_headlines:
        return (
            "I couldn't fetch any news right now. Check your internet connection.",
            "I couldn't fetch any news right now"
        )

    display = "Here's your news:\n" + "\n".join(all_headlines)
    return (display, display)
