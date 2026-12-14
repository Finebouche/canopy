#!/bin/bash
# Double-clic sur macOS. Publie les visualisations déjà présentes sur GitHub.
set -euo pipefail
cd "$(dirname "$0")/../.."
url=https://finebouche.github.io/canopy/
settings=https://github.com/Finebouche/canopy/settings/pages
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
repo=$PWD
git init -q "$tmp/site"
cd "$tmp/site"

if [[ ${1:-} == --test ]]; then
    remote="$repo"
else
    remote=$(git -C "$repo" remote get-url --push origin)
    case "$remote" in
        git@github.com:Finebouche/canopy.git|https://github.com/Finebouche/canopy.git) ;;
        *) echo "Dépôt distant inattendu. Publication annulée." >&2; exit 1 ;;
    esac
    echo "Vérification de la version publique de Canopy…"
fi
git remote add origin "$remote"
git fetch --quiet --depth=1 --no-tags origin refs/heads/main
source_commit=$(git rev-parse FETCH_HEAD)

git read-tree "$source_commit:visualisations"
git rm -qr --cached -f -- outils
git show :index.html | python3 -c '
import re, sys
html = sys.stdin.read()
html = re.sub(r"""<a class="card" href="résultats/phrases_des_classes.html">.*?</a>""",
    """<div class="card"><strong>Phrases d’une classe</strong><span>Galerie complète disponible uniquement en local.</span></div>""", html)
print(html.replace("UMAP 3D des phrases, selon leur rythme.", "UMAP 3D des phrases selon leur rythme. Écoute disponible uniquement en local."), end="")
' > "$tmp/index.html"
test -s "$tmp/index.html"
git update-index --add --cacheinfo 100644 "$(git hash-object -w "$tmp/index.html")" index.html
git update-index --add --cacheinfo 100644 "$(git hash-object -w --stdin </dev/null)" .nojekyll
tree=$(git write-tree)
if [[ ${1:-} == --test ]]; then
    git ls-tree "$tree"
    exit 0
fi

set --
published=$(git ls-remote --heads origin refs/heads/gh-pages)
if [[ -n "$published" ]]; then
    git fetch --no-tags origin refs/heads/gh-pages
    previous=$(git rev-parse FETCH_HEAD)
    if [[ $(git log -1 --format=%s "$previous") != "Visualisations de Canopy depuis "* ]]; then
        echo "La branche gh-pages est déjà utilisée. Publication annulée." >&2
        exit 1
    fi
    set -- -p "$previous"
fi
commit=$(git commit-tree "$tree" "$@" -m "Visualisations de Canopy depuis $source_commit")
git push origin "$commit:refs/heads/gh-pages"
echo "Branche gh-pages envoyée. Vérification de $url"
for attempt in {1..12}; do
    if curl -fsL --max-time 8 "$url" | grep -q 'Visualisations de canopy'; then
        echo "Site accessible sur $url"
        open "$url"
        exit 0
    fi
    sleep 5
done
echo "Mise en ligne non confirmée. Dans Pages, vérifie la source Deploy from a branch, gh-pages, / (root), puis Save."
open "$settings"
