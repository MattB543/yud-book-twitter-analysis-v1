"""
Streamlit Dashboard V2 for "If Anyone Builds It, Everyone Dies"

Focuses on:
1) Launch tweet metrics
2) Bar chart comparing Launch vs Quoted vs Searched
3) Top authors (replies, likes, activity)
4) All mentioned links
5) Full tweets table (with clickable URLs)
"""

from __future__ import annotations

import os
import json
from typing import Dict, List

import pandas as pd
import streamlit as st
import plotly.express as px


# ----------------------
# Page configuration
# ----------------------
st.set_page_config(
    page_title="Book Launch — Tweet Analysis (V2)",
    page_icon="📘",
    layout="wide",
)


# ----------------------
# Constants / Labels
# ----------------------
BOOK_TWEET_ID = "1922710969785917691"  # Yud launch tweet

SOURCE_LABELS = {
    "ai_safety_analysis": "Launch Tweet",
    "quotes_analysis": "Quoted Tweets",
    "search_results": "Searched Tweets",
    # Replies dataframe uses this source
    "ai_safety_threads": "Launch Replies",
}

TWEET_TYPE_LABELS = {
    "original": "parent",
    "quote": "quote",
    # Keep "mention" to distinguish searched tweets that aren't quotes/replies
    "mention": "mention",
}


# ----------------------
# Data Loading
# ----------------------
@st.cache_data(show_spinner=False)
def load_data() -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}

    if not os.path.exists("processed_data"):
        st.error("processed_data folder not found. Please run the data processing first.")
        st.stop()

    # Read tweets.csv
    try:
        tweets = pd.read_csv(
            "processed_data/tweets.csv",
            dtype={"tweet_id": str, "original_tweet_id": str},
        )
        if "created_at" in tweets.columns:
            tweets["created_at"] = pd.to_datetime(tweets["created_at"], errors="coerce")
    except Exception as e:
        st.error(f"Failed to load tweets.csv: {e}")
        tweets = pd.DataFrame()

    # Read replies.csv
    try:
        replies = pd.read_csv(
            "processed_data/replies.csv",
            dtype={"reply_id": str, "parent_tweet_id": str},
        )
        if "created_at" in replies.columns:
            replies["created_at"] = pd.to_datetime(replies["created_at"], errors="coerce")
    except Exception as e:
        st.error(f"Failed to load replies.csv: {e}")
        replies = pd.DataFrame()

    # Read links.csv
    try:
        links = pd.read_csv("processed_data/links.csv")
    except Exception as e:
        st.warning(f"links.csv not available or failed to load: {e}")
        links = pd.DataFrame()

    # Read authors.csv (optional)
    try:
        authors = pd.read_csv("processed_data/authors.csv")
    except Exception:
        authors = pd.DataFrame()

    # Read summary.json (optional)
    summary = {}
    try:
        with open("processed_data/summary.json", "r") as f:
            summary = json.load(f)
    except Exception:
        pass

    data["tweets"] = tweets
    data["replies"] = replies
    data["links"] = links
    data["authors"] = authors
    data["summary"] = summary
    return data


# ----------------------
# Helpers
# ----------------------
def label_source(value: str) -> str:
    return SOURCE_LABELS.get(value, value)


def label_tweet_type(value: str) -> str:
    return TWEET_TYPE_LABELS.get(value, value)


def build_launch_metrics(tweets: pd.DataFrame, replies: pd.DataFrame) -> Dict[str, int | None]:
    """Compute metrics for the single launch tweet.

    - likes, retweets, replies (direct), views from tweets.csv
    - quotes: count of collected quote tweets pointing to this original
    - bookmarks: from bookmark_count column when available
    """
    launch_row = tweets.loc[tweets["tweet_id"] == BOOK_TWEET_ID]
    if launch_row.empty:
        return {
            "likes": 0,
            "retweets": 0,
            "replies": 0,
            "views": 0,
            "quotes": 0,
            "bookmarks": 0,
        }

    r = launch_row.iloc[0]

    likes = int(r.get("like_count", 0) or 0)
    retweets = int(r.get("retweet_count", 0) or 0)
    replies_ct = int(r.get("reply_count", 0) or 0)
    views = int(r.get("view_count", 0) or 0)
    bookmarks = int(r.get("bookmark_count", 0) or 0)

    # Count collected quotes from tweets.csv
    quotes_ct = 0
    if "original_tweet_id" in tweets.columns and "tweet_type" in tweets.columns:
        quotes_ct = int(
            tweets.loc[
                (tweets["tweet_type"] == "quote") & (tweets["original_tweet_id"] == BOOK_TWEET_ID)
            ].shape[0]
        )

    return {
        "likes": likes,
        "retweets": retweets,
        "replies": replies_ct,
        "views": views,
        "quotes": quotes_ct,
        "bookmarks": bookmarks,
    }


def build_source_aggregates(tweets: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tweets by source for counts and engagement.

    Returns a tidy dataframe with columns: Type, Metric, Value
    where Type in [Launch Tweet, Quoted Tweets, Searched Tweets]
    and Metric in [Tweets, Likes, Replies, Views].
    """
    if tweets.empty:
        return pd.DataFrame(columns=["Type", "Metric", "Value"])  # empty safe

    # Compute aggregates by raw source
    grouped = (
        tweets.groupby("source")
        .agg(
            tweets=("tweet_id", "count"),
            likes=("like_count", "sum"),
            replies=("reply_count", "sum"),
            views=("view_count", "sum"),
        )
        .reset_index()
    )

    # Keep only our 3 canonical types
    grouped = grouped[grouped["source"].isin(["ai_safety_analysis", "quotes_analysis", "search_results"])].copy()
    grouped["Type"] = grouped["source"].map(label_source)

    tidy_rows: List[Dict[str, str | int]] = []
    for _, row in grouped.iterrows():
        for metric_key, metric_label in (
            ("tweets", "Tweets"),
            ("likes", "Likes"),
            ("replies", "Replies"),
            ("views", "Views"),
        ):
            tidy_rows.append({
                "Type": row["Type"],
                "Metric": metric_label,
                "Value": int(row[metric_key] or 0),
            })

    tidy_df = pd.DataFrame(tidy_rows)
    # Ensure predictable order
    type_order = ["Launch Tweet", "Quoted Tweets", "Searched Tweets"]
    metric_order = ["Tweets", "Likes", "Replies", "Views"]
    tidy_df["Type"] = pd.Categorical(tidy_df["Type"], categories=type_order, ordered=True)
    tidy_df["Metric"] = pd.Categorical(tidy_df["Metric"], categories=metric_order, ordered=True)
    tidy_df = tidy_df.sort_values(["Type", "Metric"]).reset_index(drop=True)
    return tidy_df


def build_author_leaderboards(tweets: pd.DataFrame, replies: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Return three leaderboards:
    - most_replies_received: sum of reply_count across authored posts (tweets + replies)
    - most_likes_received: sum of likes across authored posts (tweets + replies)
    - most_active: count of authored posts (tweets + replies)
    """
    # Normalize to a single 'posts' dataframe with author + metrics
    tweet_posts = pd.DataFrame()
    if not tweets.empty:
        tweet_posts = tweets[["author", "like_count", "reply_count"]].copy()
        tweet_posts["like_count"] = tweet_posts["like_count"].fillna(0).astype(int)
        tweet_posts["reply_count"] = tweet_posts["reply_count"].fillna(0).astype(int)

    reply_posts = pd.DataFrame()
    if not replies.empty:
        # Exclude the launch tweet row that appears in replies.csv (where reply_id == parent)
        rp = replies.copy()
        rp = rp[rp.get("reply_id") != rp.get("parent_tweet_id")]
        cols = [c for c in ["author", "like_count", "reply_count"] if c in rp.columns]
        if cols:
            reply_posts = rp[cols].copy()
            # Some replies may lack reply_count; fill
            for c in ["like_count", "reply_count"]:
                if c in reply_posts.columns:
                    reply_posts[c] = reply_posts[c].fillna(0).astype(int)
            # Ensure both cols exist
            if "reply_count" not in reply_posts.columns:
                reply_posts["reply_count"] = 0
            if "like_count" not in reply_posts.columns:
                reply_posts["like_count"] = 0

    posts = pd.concat([tweet_posts, reply_posts], ignore_index=True) if not tweet_posts.empty or not reply_posts.empty else pd.DataFrame(columns=["author", "like_count", "reply_count"])
    posts["author"] = posts["author"].fillna("(unknown)")

    # Aggregations
    agg = posts.groupby("author").agg(
        replies_received=("reply_count", "sum"),
        likes_received=("like_count", "sum"),
        posts_authored=("reply_count", "count"),  # count rows per author
    ).reset_index()

    return {
        "most_replies_received": agg.sort_values("replies_received", ascending=False).head(10).reset_index(drop=True),
        "most_likes_received": agg.sort_values("likes_received", ascending=False).head(10).reset_index(drop=True),
        "most_active": agg.sort_values("posts_authored", ascending=False).head(10).reset_index(drop=True),
    }


def build_links_table(links: pd.DataFrame, tweets: pd.DataFrame) -> pd.DataFrame:
    if links.empty:
        return links
    # Keep key columns and create tweet_url; drop domain and tweet_id in final view
    cols = [c for c in ["url", "mention_count", "author", "source", "tweet_id"] if c in links.columns]
    df = links[cols].copy()

    # Map link-specific sources to display labels
    link_source_labels = {
        "ai_safety_tweet": "Launch Tweet",
        "quote_tweet": "Quoted Tweets",
        "search_result": "Searched Tweets",
    }
    if "source" in df.columns:
        df["source"] = df["source"].map(lambda s: link_source_labels.get(s, s))

    # Attach tweet URL from tweets.csv if available; else construct fallback
    tweet_url_map = {}
    if not tweets.empty and "tweet_id" in tweets.columns and "url" in tweets.columns:
        tweet_url_map = tweets.set_index("tweet_id")["url"].to_dict()

    def build_tweet_url(row):
        tid = row.get("tweet_id")
        if pd.isna(tid):
            return None
        tid = str(tid)
        u = tweet_url_map.get(tid)
        if u:
            return u
        author = row.get("author")
        if pd.notna(author):
            return f"https://x.com/{author}/status/{tid}"
        return f"https://x.com/i/web/status/{tid}"

    df["tweet_url"] = df.apply(build_tweet_url, axis=1)

    # Sort by mention count desc if present
    if "mention_count" in df.columns:
        df = df.sort_values("mention_count", ascending=False)

    # Reorder columns for display
    show_cols = [c for c in ["url", "tweet_url", "author", "source", "mention_count"] if c in df.columns]
    return df[show_cols].reset_index(drop=True)


def build_all_tweets_table(tweets: pd.DataFrame, replies: pd.DataFrame) -> pd.DataFrame:
    """Combine tweets.csv + replies.csv into a unified table with required columns."""
    tweet_cols = {
        "source": "Source",
        "like_count": "Likes",
        "view_count": "Views",
        "reply_count": "Comments",
        "author": "Author",
        "url": "URL",
        "tweet_type": "Tweet Type",
        "created_at": "Created At",
        "text": "Text",
        "bookmark_count": "Bookmarks",
    }

    tweets_part = pd.DataFrame()
    if not tweets.empty:
        keep_cols = [c for c in tweet_cols.keys() if c in tweets.columns]
        tweets_part = tweets[keep_cols].copy()
        # Map labels
        if "source" in tweets_part.columns:
            tweets_part["source"] = tweets_part["source"].map(label_source)
        if "tweet_type" in tweets_part.columns:
            tweets_part["tweet_type"] = tweets_part["tweet_type"].map(label_tweet_type)
        # Rename
        tweets_part = tweets_part.rename(columns=tweet_cols)

    replies_part = pd.DataFrame()
    if not replies.empty:
        # Exclude the launch tweet row that appears in replies.csv
        rp = replies.copy()
        rp = rp[rp.get("reply_id") != rp.get("parent_tweet_id")]
        # Build URL for replies
        if "reply_id" in rp.columns and "author" in rp.columns:
            rp["URL"] = rp.apply(
                lambda r: f"https://x.com/{r['author']}/status/{r['reply_id']}" if pd.notna(r.get("author")) and pd.notna(r.get("reply_id")) else None,
                axis=1,
            )
        # Prepare columns to align
        replies_part = pd.DataFrame({
            "Source": SOURCE_LABELS.get("ai_safety_threads", "ai_safety_threads"),
            "Likes": rp.get("like_count", pd.Series([0]*len(rp))).fillna(0).astype(int),
            "Views": rp.get("view_count", pd.Series([0]*len(rp))).fillna(0).astype(int),
            "Comments": rp.get("reply_count", pd.Series([0]*len(rp))).fillna(0).astype(int),
            "Author": rp.get("author", pd.Series(["(unknown)"]*len(rp))).fillna("(unknown)"),
            "URL": rp.get("URL", pd.Series([None]*len(rp))),
            "Tweet Type": pd.Series(["reply"] * len(rp)),
            "Created At": rp.get("created_at", pd.Series([pd.NaT]*len(rp))),
            "Text": rp.get("text", pd.Series([None]*len(rp))),
            "Bookmarks": rp.get("bookmark_count", pd.Series([0]*len(rp))).fillna(0).astype(int),
        })

    combined = pd.concat([tweets_part, replies_part], ignore_index=True)

    # Ensure consistent dtypes for display
    for c in ["Likes", "Comments", "Bookmarks", "Views"]:
        if c in combined.columns:
            combined[c] = combined[c].fillna(0).astype(int)
    return combined


# ----------------------
# UI Sections
# ----------------------
def section_launch_metrics(tweets: pd.DataFrame, replies: pd.DataFrame) -> None:
    st.header("Launch Tweet — @ESYudkowsky")
    metrics = build_launch_metrics(tweets, replies)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Likes", f"{metrics['likes']:,}")
    c2.metric("Retweets", f"{metrics['retweets']:,}")
    c3.metric("Replies", f"{metrics['replies']:,}")
    c4.metric("Quotes (collected)", f"{metrics['quotes']:,}")
    c5.metric("Bookmarks", f"{metrics['bookmarks']:,}")
    c6.metric("Views", f"{metrics['views']:,}")

    # Link to the tweet
    st.write(
        f"Tweet URL: https://x.com/ESYudkowsky/status/{BOOK_TWEET_ID}"
    )


def section_combined_stats(tweets: pd.DataFrame, replies: pd.DataFrame) -> None:
    """Show combined totals across dashboard tweets excluding parent/original tweets.

    Excludes rows where tweet_type == 'original' (e.g., the launch tweet),
    so we summarize quotes + searched tweets only.
    """
    if tweets.empty:
        return

    df = tweets.copy()
    if "tweet_type" in df.columns:
        # Include all non-original tweets, plus always include the launch tweet
        try:
            include_launch = df["tweet_id"].astype(str) == BOOK_TWEET_ID
        except Exception:
            include_launch = False
        df = df[(df["tweet_type"] != "original") | (include_launch)].copy()

    # Totals from included tweets
    tweets_count = int(len(df))
    total_likes = int(df.get("like_count", 0).fillna(0).sum()) if "like_count" in df.columns else 0
    total_replies = int(df.get("reply_count", 0).fillna(0).sum()) if "reply_count" in df.columns else 0
    total_views = int(df.get("view_count", 0).fillna(0).sum()) if "view_count" in df.columns else 0

    # Include replies' likes and views where parent_tweet_id is in the included set
    if not replies.empty and "parent_tweet_id" in replies.columns:
        included_ids = set(df.get("tweet_id", pd.Series(dtype=str)).astype(str))
        rp = replies[replies["parent_tweet_id"].astype(str).isin(included_ids)].copy()
        if not rp.empty:
            if "like_count" in rp.columns:
                total_likes += int(rp["like_count"].fillna(0).astype(int).sum())
            if "view_count" in rp.columns:
                total_views += int(rp["view_count"].fillna(0).astype(int).sum())

    st.subheader("All Combined Stats")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tweets", f"{tweets_count:,}")
    c2.metric("Likes", f"{total_likes:,}")
    c3.metric("Replies", f"{total_replies:,}")
    c4.metric("Views", f"{total_views:,}")


def section_bar_chart_by_source(tweets: pd.DataFrame) -> None:
    st.header("Launch vs Quoted vs Searched")
    tidy = build_source_aggregates(tweets)
    if tidy.empty:
        st.info("No tweets available to plot.")
        return

    order = ["Launch Tweet", "Quoted Tweets", "Searched Tweets"]

    def plot_metric(metric_label: str, title: str):
        dfm = tidy[tidy["Metric"] == metric_label].sort_values("Type")
        total = int(dfm["Value"].sum()) if not dfm.empty else 0
        fig = px.bar(
            dfm,
            x="Type",
            y="Value",
            category_orders={"Type": order},
            title=f"{title} ({total:,} Total)",
            color="Type",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(showlegend=False, yaxis_title=None, xaxis_title=None)
        return fig

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_metric("Tweets", "Number of Tweets"), use_container_width=True)
    with col2:
        st.plotly_chart(plot_metric("Likes", "Likes by Source"), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(plot_metric("Replies", "Replies by Source"), use_container_width=True)
    with col4:
        st.plotly_chart(plot_metric("Views", "Views by Source"), use_container_width=True)

    # Combined normalized chart (Option A): percent share per metric
    # For each Metric, show each Source's share of the total for that metric
    if not tidy.empty:
        norm = tidy.copy()
        denom = norm.groupby("Metric")["Value"].transform("sum")
        # Avoid division by zero
        norm["Percent"] = (norm["Value"] / denom).fillna(0)
        fig_norm = px.bar(
            norm,
            x="Metric",
            y="Percent",
            color="Type",
            barmode="group",
            category_orders={"Type": order, "Metric": ["Tweets", "Likes", "Replies", "Views"]},
            title="Normalized Share by Source (per Metric)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_norm.update_yaxes(tickformat=".0%", range=[0, 1], title=None)
        fig_norm.update_layout(xaxis_title=None)
        st.plotly_chart(fig_norm, use_container_width=True)


def build_author_summary_table(tweets: pd.DataFrame, replies: pd.DataFrame) -> pd.DataFrame:
    """Aggregate authors into a single table with:
    - Replies: sum of reply_count across authored posts (tweets + replies)
    - Likes: sum of like_count across authored posts (tweets + replies)
    - Posts: count of authored posts (tweets + replies)
    - Top Tweet: URL of the author's tweet with max view_count
    - Total Views: sum of view_count across the author's tweets
    """
    # Normalize posts
    tweet_posts = pd.DataFrame(columns=["author", "like_count", "reply_count", "view_count", "url"])
    if not tweets.empty:
        cols = [c for c in ["author", "like_count", "reply_count", "view_count", "url"] if c in tweets.columns]
        tweet_posts = tweets[cols].copy()
        for c in ["like_count", "reply_count", "view_count"]:
            if c in tweet_posts.columns:
                tweet_posts[c] = tweet_posts[c].fillna(0).astype(int)
        tweet_posts["author"] = tweet_posts["author"].fillna("(unknown)")

    reply_posts = pd.DataFrame(columns=["author", "like_count", "reply_count", "view_count", "reply_id"])
    if not replies.empty:
        cols = [c for c in ["author", "like_count", "reply_count", "view_count", "reply_id"] if c in replies.columns]
        reply_posts = replies[cols].copy()
        for c in ["like_count", "reply_count", "view_count"]:
            if c in reply_posts.columns:
                reply_posts[c] = reply_posts[c].fillna(0).astype(int)
        reply_posts["author"] = reply_posts["author"].fillna("(unknown)")

    # Aggregates: replies + likes across tweets+replies, posts count
    posts = pd.concat([tweet_posts[["author", "like_count", "reply_count"]], reply_posts], ignore_index=True)
    agg = posts.groupby("author").agg(
        Replies=("reply_count", "sum"),
        Likes=("like_count", "sum"),
        Posts=("reply_count", "count"),
    ).reset_index().rename(columns={"author": "Author"})

    # Total views and top item per author from tweets + replies
    views_df = pd.DataFrame(columns=["Author", "Total Views", "Top Tweet"])
    tmp_t = tweet_posts.copy()
    tmp_t = tmp_t.rename(columns={"author": "Author"})
    tmp_t["item_view"] = tmp_t.get("view_count", 0)
    tmp_t["item_url"] = tmp_t.get("url")

    tmp_r = reply_posts.copy()
    tmp_r = tmp_r.rename(columns={"author": "Author"})
    # Build reply URLs
    def reply_url(row):
        a = row.get("Author")
        rid = row.get("reply_id")
        if pd.isna(a) or pd.isna(rid):
            return None
        return f"https://x.com/{a}/status/{rid}"
    tmp_r["item_view"] = tmp_r.get("view_count", 0)
    tmp_r["item_url"] = tmp_r.apply(reply_url, axis=1)

    combo = pd.concat([tmp_t[["Author", "item_view", "item_url"]], tmp_r[["Author", "item_view", "item_url"]]], ignore_index=True)
    if not combo.empty:
        total_views = combo.groupby("Author")["item_view"].sum().reset_index().rename(columns={"item_view": "Total Views"})
        # Top by view_count; fallback to likes could be added if needed, but view_count present now
        idx = combo.groupby("Author")["item_view"].idxmax()
        top_urls = combo.loc[idx, ["Author", "item_url"]].rename(columns={"item_url": "Top Tweet"})
        views_df = total_views.merge(top_urls, on="Author", how="left")

    out = agg.merge(views_df, on="Author", how="left")
    out["Total Views"] = out["Total Views"].fillna(0).astype(int)

    # No additional fallback needed since we now consider replies' view counts too
    # Order: Author, Top Tweet, Replies, Likes, Posts, Total Views (final column)
    cols = [c for c in ["Author", "Top Tweet", "Replies", "Likes", "Posts", "Total Views"] if c in out.columns]
    out = out[cols]
    # Sort by Replies desc, then Likes, then Posts
    out = out.sort_values(["Replies", "Likes", "Posts"], ascending=False, kind="mergesort").reset_index(drop=True)
    return out


def section_author_leaderboards(tweets: pd.DataFrame, replies: pd.DataFrame) -> None:
    st.header("Top Authors")
    table = build_author_summary_table(tweets, replies)
    column_config = {}
    try:
        linkcol = st.column_config.LinkColumn  # type: ignore[attr-defined]
        if "Top Tweet" in table.columns:
            column_config["Top Tweet"] = linkcol("Top Tweet", width="medium")
    except Exception:
        column_config = {}

    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
    )


def section_links_table(links: pd.DataFrame, tweets: pd.DataFrame) -> None:
    st.header("All Mentioned Links")
    df = build_links_table(links, tweets)
    if df.empty:
        st.info("No links found.")
        return

    # Prefer showing the canonical URL as clickable
    if "url" in df.columns:
        # Fallback if LinkColumn isn't available
        linkcol = None
        try:
            linkcol = st.column_config.LinkColumn  # type: ignore[attr-defined]
        except Exception:
            linkcol = None

        if linkcol is not None:
            column_config = {
                "url": linkcol("URL", width="medium"),
            }
            if "tweet_url" in df.columns:
                column_config["tweet_url"] = linkcol("Tweet URL", width="medium")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config=column_config,
            )
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


def section_all_tweets_table(tweets: pd.DataFrame, replies: pd.DataFrame) -> None:
    st.header("All Tweets (with URLs)")
    df = build_all_tweets_table(tweets, replies)
    if df.empty:
        st.info("No tweets found.")
        return

    # Configure URL column as clickable
    column_config = {}
    try:
        linkcol = st.column_config.LinkColumn  # type: ignore[attr-defined]
        column_config = {"URL": linkcol("URL")}
    except Exception:
        column_config = {}
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
    )


# ----------------------
# App Entry
# ----------------------
def main() -> None:
    st.title("If Anyone Builds It, Everyone Dies — Twitter Analysis (V2)")
    st.caption("Focused, high-signal view over launch, quotes, searches, authors, links, and all tweets.")

    data = load_data()
    tweets = data.get("tweets", pd.DataFrame())
    replies = data.get("replies", pd.DataFrame())
    links = data.get("links", pd.DataFrame())

    # 1) Launch tweet metrics
    section_launch_metrics(tweets, replies)
    # Combined totals across dashboard tweets (excluding parent/original)
    section_combined_stats(tweets, replies)
    st.markdown("---")

    # 2) Bar chart card comparing sources
    section_bar_chart_by_source(tweets)
    st.markdown("---")

    # 3) Author leaderboards
    section_author_leaderboards(tweets, replies)
    st.markdown("---")

    # 4) Links table
    section_links_table(links, tweets)
    st.markdown("---")

    # 5) Full tweets table
    section_all_tweets_table(tweets, replies)


if __name__ == "__main__":
    main()
