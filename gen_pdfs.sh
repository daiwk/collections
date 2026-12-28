#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$repo_dir"
python_bin=${PYTHON:-python3}
pdf_output_dir=${PDF_OUTPUT_DIR:-"$HOME/Downloads/同步空间/daiwk_llm_pdfs"}
learning_only=${LEARNING_ONLY:-0}
note_source=posts/llm_note.md.raw
note_page=posts/4.llm_note.md
note_version=
paths=(learning assets gen_pdfs.sh posts/7.learning.md)

# The author edits this note by hand and may already have staged it.
# Compare against HEAD so staged and unstaged edits both rebuild the page.
if [[ $learning_only == 1 ]] && ! git diff --quiet HEAD -- "$note_source"; then
    note_version=$(git hash-object "$note_source")
    paths+=("$note_source" "$note_page")
fi

# Scoped commits use --only, leaving other staged paths alone. The full
# book build allows the author to pre-stage the note and assets.
if [[ ${SKIP_GIT:-0} != 1 && $learning_only != 1 ]] &&
   ! git diff --cached --quiet -- . ":(exclude)$note_source" ':(exclude)assets/'; then
    printf '%s\n' 'The Git index contains other changes; check them before a full book build.' >&2
    exit 1
fi

command -v "$python_bin" >/dev/null
command -v pandoc >/dev/null
command -v xelatex >/dev/null

# Do not let local generator imports become staged learning-site artifacts.
export PYTHONDONTWRITEBYTECODE=1
# Keep ../assets references valid while isolating intermediate files.
build_dir=$(mktemp -d "$repo_dir/.pdf-build.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT

# Shared assets are also loaded by the Node reader below. Prepare them before
# rendering/printing; gen_learning.py also handles direct HTML-only generation.
"$python_bin" -c 'from learning.link_code import sync; sync(assets_only=True)'
if [[ $learning_only == 1 ]]; then
    # Refresh the reader first, so gen_learning can validate all cross-links.
    node learning/render_dives.js
    "$python_bin" learning/print_dives.py "$build_dir/deep-dives.pdf"
else
    "$python_bin" gen_dot_sub.py
fi
"$python_bin" gen_learning.py --interview-pdf-input "$build_dir/learning.md"
pandoc "$build_dir/learning.md" --pdf-engine=xelatex -V CJKmainfont='Heiti SC' \
    -V mainfont='Times New Roman' -V geometry:margin=0.8in -V papersize=a4 \
    -V fontsize=12pt -V linestretch=1.2 -V linkcolor=teal --highlight-style=tango -o "$build_dir/learning.pdf"

change_format() {
    local raw_name=$1
    local out_name=$2
    local index=$3
    shift 3
    local final_out_name="${index}.${out_name}"
    "$python_bin" ./posts/change_format_pdf.py < "./posts/$raw_name.md.raw" > "$build_dir/${final_out_name}-pdf.md"
    "$python_bin" ./posts/change_format_md.py < "./posts/$raw_name.md.raw" > "./posts/${final_out_name}.md"
    (
        cd "$build_dir"
        pandoc -N -s --toc --toc-depth=5 --pdf-engine=xelatex --columns=30 --standalone --html-q-tags -V CJKmainfont='Heiti SC' -V mainfont='Times New Roman' -V geometry:margin=1in --metadata linkcolor=blue -f markdown+markdown_in_html_blocks+smart+raw_html-implicit_figures --highlight-style tango "$@" "./${final_out_name}-pdf.md" -o "./${out_name}.pdf"
    )
}

if [[ -n $note_version ]]; then
    change_format llm_note llm_note 4
elif [[ $learning_only != 1 ]]; then
    change_format pre_llm pre_llm 1.1
    change_format llm_intro llm_intro 1.2
    change_format llm_archs llm_archs 1.3
    change_format llm_sft_and_usages llm_sft_and_usages 1.4
    change_format llm_alignment llm_alignment 1.5
    change_format llm_multimodal llm_multimodal 1.6
    change_format llm_recommend llm_recommend 1.7
    change_format llm_o1 llm_o1 1.8
    change_format llm_others llm_others 1.9

    change_format recommend recommend 2
    change_format llm_rec_summary llm_rec_summary 3
    change_format llm_note llm_note 4
    change_format llm_agentic llm_agentic 5
    change_format llm_math llm_math 6
    change_format int-ml int-ml 8
    change_format full collections 9
    change_format bitter_lesson bitter_lesson 00
    # Preserve Unicode symbols and wrap long fenced prompts in the video notes.
    cat > "$build_dir/ai_videos.tex" <<'TEX'
\usepackage{fvextra}
\RecustomVerbatimEnvironment{verbatim}{Verbatim}{breaklines,breakanywhere,fontsize=\small,breaksymbolleft={}}
TEX
    change_format ai_videos ai_videos 01 -V monofont=Menlo -H ai_videos.tex
fi
mkdir -p "$pdf_output_dir"
mv "$build_dir"/*.pdf "$pdf_output_dir/"
printf 'PDFs generated in %s\n' "$pdf_output_dir"

if [[ ${SKIP_GIT:-0} == 1 ]]; then
    exit 0
fi

if [[ $learning_only == 1 ]]; then
    if [[ -n $note_version && $(git hash-object "$note_source") != "$note_version" ]]; then
        printf '%s\n' 'The note changed during the build. Rebuild to publish matching Markdown and PDF.' >&2
        exit 1
    fi
    git add -- "${paths[@]}"
    git commit --only -m "${COMMIT_MESSAGE:-Update learning lectures}" -- "${paths[@]}"
else
    git add -- learning assets posts gen_pdfs.sh gen_dot_sub.py gen_learning.py publish deep-research-assets notes
    git commit -m "${COMMIT_MESSAGE:-x}"
fi
git push

