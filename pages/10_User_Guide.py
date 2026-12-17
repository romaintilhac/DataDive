from pathlib import Path
import re
from html import escape

import streamlit as st
from utils.navigation import render_page_intro, render_sidebar_navigation

render_sidebar_navigation()

guide_path = Path(__file__).resolve().parent.parent / "docs" / "USER_GUIDE.md"
st.title("DataDive user guide")
render_page_intro("A field guide to bringing data in, preparing it, exploring it, and keeping useful outputs.")

guide_text = guide_path.read_text(encoding="utf-8")
lead, remainder = guide_text.split("## On this page", maxsplit=1)
index_text, body = remainder.split("\n## Start here", maxsplit=1)
intro = lead.split("\n", maxsplit=1)[1].strip()
st.markdown(intro)

index_items = re.findall(r"^- \[(.+?)\]\(#([a-z0-9-]+)\)$", index_text, flags=re.MULTILINE)
card_copy = {
    "start-here": ("🚀", "Find your way around, then follow a worked path from import to a first plot."),
    "prepare-and-manage-data": ("🧪", "Review quality flags, trace library changes, and combine compatible tables."),
    "explore-and-learn": ("📊", "Choose a plot, link samples, build panels, and practice with the teaching suites."),
    "relational-data": ("🗂️", "Connect localities, samples, analytical runs, and measurements in a GeoPackage."),
    "save-share-and-run-datadive": ("💾", "Save backups and understand hosted and local sessions."),
    "troubleshooting-and-reference": ("🧭", "Find fixes, definitions, and citation guidance when you need them."),
}
st.markdown(
    """<style>
    html {scroll-behavior:smooth;scroll-padding-top:6rem;}
    .guide-anchor-target {height:0;scroll-margin-top:6rem;}
    [class*="st-key-guide-index-card-"] {background:#fff;border:1px solid #dfe6ec !important;border-radius:.75rem;min-height:8.6rem;transition:box-shadow .16s ease,transform .16s ease;}
    [class*="st-key-guide-index-card-"]:hover {box-shadow:0 5px 16px rgba(18,59,99,.1);transform:translateY(-2px);}
    [class*="st-key-guide-index-card-"] h4 {margin:.05rem 0 .45rem;font-size:1.04rem;}
    [class*="st-key-guide-index-card-"] h4 a {color:#123b63;text-decoration:none;}
    [class*="st-key-guide-index-card-"] h4 a:hover {color:#087f75;text-decoration:underline;}
    </style>""",
    unsafe_allow_html=True,
)
st.subheader("Choose a section")
st.caption("Six broad chapters keep the guide easy to scan. Each card jumps to its chapter; detailed steps remain inside the chapter.")
card_columns = st.columns(3, gap="medium")
for index, (title, anchor) in enumerate(index_items):
    icon, description = card_copy.get(anchor, ("📘", "Open this section of the guide."))
    with card_columns[index % len(card_columns)]:
        with st.container(border=True, key=f"guide-index-card-{anchor}"):
            st.markdown(f"#### [{icon} {escape(title)} →](#{anchor})")
            st.caption(description)

body = "## Start here" + body
sections = re.split(r"(?m)(?=^## )", body.strip())
anchor_by_title = {title: anchor for title, anchor in index_items}
for section in sections:
    heading = re.match(r"##\s+(.+)", section)
    if heading:
        anchor = anchor_by_title.get(heading.group(1).strip())
        if anchor:
            st.markdown(
                f'<div id="{escape(anchor, quote=True)}" class="guide-anchor-target"></div>',
                unsafe_allow_html=True,
            )
    st.markdown(section)
