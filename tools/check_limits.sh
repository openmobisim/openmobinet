#!/bin/bash
# The budgets, checked by the build. A change that breaks one is not merged, but for the line counts, which are
# goals: over one, a warning is printed and the build goes on.
#   goals: no source file over 800 lines (Rust and Python; functions over 80 lines are clippy's too_many_lines);
#          Rust under 3 000 lines in all, Python under 8 000
#   every parameter read by a test  (the rows of PARAMETERS.md; each name found in a file under tests/)
#   the core is pure Rust           (crates/core depends neither on crates/binding nor on pyo3)
#   the handbook at most 60 lines, the status file at most 40, the specification at most 150   (only when
#       LIMITS_WORKSPACE names the folder that holds them as CLAUDE.md, STATUS.md and SPEC.md; CI skips it)
# Run from anywhere inside the repository. Exit 1 when a budget that is not a goal is broken, 0 otherwise.
set -o pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2
fail=0
breach() { echo "limits: $*" >&2; fail=1; }
# A line count over its goal is said, not failed: the counts are goals.
over() { echo "limits: WARNING, over a goal: $*" >&2; }
lines() { [ "$#" -gt 0 ] && cat "$@" | wc -l | tr -d ' ' || echo 0; }

rs=()
while IFS= read -r f; do rs+=("$f"); done < <(git ls-files -co --exclude-standard '*.rs' | sort -u)
py=()
while IFS= read -r f; do py+=("$f"); done < <(git ls-files -co --exclude-standard '*.py' | sort -u)

for f in "${rs[@]}" "${py[@]}"; do
  n=$(lines "$f")
  [ "$n" -gt 800 ] && over "$f has $n lines (goal 800)"
done
total_rs=$(lines "${rs[@]}"); [ "$total_rs" -gt 3000 ] && over "Rust has $total_rs lines (goal 3 000)"
total_py=$(lines "${py[@]}"); [ "$total_py" -gt 8000 ] && over "Python has $total_py lines (goal 8 000)"

# Parameters: the rows of the table in PARAMETERS.md after its header and rule lines.
params=()
while IFS= read -r p; do params+=("$p"); done < <(grep -E '^\| *[A-Za-z_][A-Za-z0-9_]* *\|' PARAMETERS.md 2>/dev/null \
  | grep -vE '^\| *Parameter *\|' | sed -E 's/^\| *([A-Za-z0-9_]+) *\|.*/\1/')
tests=()
while IFS= read -r f; do tests+=("$f"); done < <(git ls-files -co --exclude-standard 'tests/*' | sort -u)
for p in "${params[@]}"; do
  if [ "${#tests[@]}" -eq 0 ] || ! grep -qF -- "$p" "${tests[@]}"; then breach "parameter $p is read by no test"; fi
done

# The core is pure Rust: no line of its manifest, comments aside, names the binding or pyo3.
core="the core free of Python"
if [ ! -r crates/core/Cargo.toml ]; then
  breach "crates/core/Cargo.toml cannot be read"
  core="the core's manifest unread"
else
  while IFS= read -r hit; do
    breach "crates/core depends on the binding or on pyo3: Cargo.toml line $hit"
    core="the core NOT free of Python"
  done < <(grep -nE 'binding|pyo3' crates/core/Cargo.toml | grep -vE '^[0-9]+:[[:space:]]*#')
fi

# The handbook, the status file and the specification, outside this tree.
if [ -n "${LIMITS_WORKSPACE:-}" ]; then
  for budget in "CLAUDE.md 60 handbook" "STATUS.md 40 status file" "SPEC.md 150 specification"; do
    read -r file most what <<< "$budget"
    if [ ! -r "$LIMITS_WORKSPACE/$file" ]; then
      breach "the $what ($file in LIMITS_WORKSPACE) cannot be read"
      continue
    fi
    n=$(wc -l < "$LIMITS_WORKSPACE/$file" | tr -d ' ')
    [ "$n" -gt "$most" ] && breach "the $what has $n lines (at most $most)"
  done
fi

echo "limits: Rust $total_rs, Python $total_py lines; ${#params[@]} parameters; $core"
exit "$fail"
