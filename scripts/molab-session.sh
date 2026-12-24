#!/bin/sh
# Keeps the marimo session files of the notebooks in pfund_official/ up to date: molab shows a
# notebook's outputs from its session file. They are always made without parameters, i.e. from
# the sample data, in a clean copy of the staged files, so the outputs of a real backtest left
# by marimo's editor never get committed. A notebook that can't run is skipped with a warning.
#
#   pre-commit:  put fresh session files in the commit. The working tree is left alone, since
#                prek couldn't restore unstaged changes to a file that a hook also changed
#   post-commit: update the working tree with the committed session files
set -eu

notebooks=src/pfund/hub/notebooks/pfund_official
samples=src/pfund/hub/samples
sessions=$notebooks/__marimo__/session

case "$1" in
pre-commit)
    # git GUIs run hooks with a minimal PATH
    PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"
    # always the same folder, so that uv reuses the notebooks' environments
    copy=$(git rev-parse --path-format=absolute --git-path molab-session)
    rm -rf "$copy"
    git ls-files -z -- "$notebooks" "$samples" ":!$sessions" | git checkout-index -z --stdin --prefix="$copy/"

    changed=$(git diff --cached --name-only --diff-filter=ACMRT -- "$notebooks" "$samples")
    for file in "$copy/$notebooks"/*.py; do
        name=$(basename "$file")
        session=$sessions/$name.json
        # any notebook may use the samples, so a changed sample refreshes them all
        echo "$changed" | grep -qxF -e "$notebooks/$name" -e "$session" || echo "$changed" | grep -q "^$samples/" || continue
        # --sandbox: with the notebook's own packages, like on molab
        if uvx --python 3.13 marimo@0.26.1 export session --sandbox --no-continue-on-error "$file" </dev/null >"$copy/log" 2>&1; then
            echo >> "$copy/$session"
            git update-index --add --cacheinfo "100644,$(git hash-object -w "$copy/$session"),$session"
        else
            # never block the commit, e.g. a notebook may only work with a real backtest
            echo "warning: could not run $name, its molab session file was not updated:"
            grep -i "error" "$copy/log" | head -3 || true
            # go back to the last committed one, the staged one may be from a real backtest
            git reset -q -- "$session" 2>/dev/null || git rm -q --cached --ignore-unmatch -- "$session"
            [ -n "$(git ls-files -- "$session")" ] || continue
        fi
        # prek fails a hook that leaves unstaged changes, and the working tree is still old here.
        # git ignores the difference until post-commit
        git update-index --assume-unchanged "$session"
    done
    rm -rf "$copy"
    ;;
post-commit)
    git ls-files -z -- "$sessions" | git update-index -z --no-assume-unchanged --stdin
    git diff-tree --no-commit-id --name-only --diff-filter=d -r --root HEAD -- "$sessions" |
        while read -r session; do git checkout -q HEAD -- "$session"; done
    ;;
esac
