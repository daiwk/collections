(() => {
  "use strict";

  const filters = document.querySelector(".filters");
  const search = document.getElementById("search");
  const trackFilter = document.getElementById("track-filter");
  const levelFilter = document.getElementById("level-filter");
  const count = document.getElementById("catalog-count");
  const empty = document.getElementById("no-results");
  const tracks = Array.from(document.querySelectorAll("[data-track]"), (track) => ({
    node: track,
    id: track.dataset.track,
    sections: Array.from(track.querySelectorAll("[data-section]"), (section) => ({
      node: section,
      rows: Array.from(section.querySelectorAll(".lesson-row"), (row) => ({
        node: row,
        level: row.dataset.level,
        text: (track.querySelector("h2").textContent + " " + section.querySelector("h3").textContent + " " + row.textContent).toLowerCase()
      }))
    }))
  }));

  function applyFilters() {
    const tokens = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    let visible = 0;
    for (const track of tracks) {
      const inTrack = !trackFilter.value || trackFilter.value === track.id;
      let trackCount = 0;
      for (const section of track.sections) {
        let sectionCount = 0;
        for (const row of section.rows) {
          const inLevel = !levelFilter.value || levelFilter.value === row.level;
          const matches = inTrack && inLevel && tokens.every((token) => row.text.includes(token));
          row.node.hidden = !matches;
          if (matches) sectionCount++;
        }
        section.node.hidden = sectionCount === 0;
        trackCount += sectionCount;
      }
      track.node.hidden = trackCount === 0;
      visible += trackCount;
    }
    count.textContent = "显示 " + visible + " 个专题";
    empty.hidden = visible !== 0;
  }

  function clearFilters() {
    search.value = "";
    trackFilter.value = "";
    levelFilter.value = "";
    applyFilters();
  }

  function revealAnchor(hash = location.hash) {
    const target = document.getElementById(hash.slice(1));
    if (target && target.closest("[hidden]")) {
      clearFilters();
      target.scrollIntoView();
    }
  }

  filters.hidden = false;
  count.hidden = false;
  search.addEventListener("input", applyFilters);
  trackFilter.addEventListener("change", applyFilters);
  levelFilter.addEventListener("change", applyFilters);
  document.getElementById("clear-filters").addEventListener("click", () => {
    clearFilters();
    search.focus();
  });
  for (const link of document.querySelectorAll(".track-nav a")) {
    link.addEventListener("click", () => revealAnchor(link.hash));
  }
  window.addEventListener("hashchange", () => revealAnchor());
  applyFilters();
  revealAnchor();
})();
