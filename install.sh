#!/usr/bin/env bash
# colab-fleet installer — creates a venv with the colab CLI + MCP, prints the next 2 steps.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
VENV="${VENV:-$HERE/.venv}"

echo "==> creating venv: $VENV"
"$PY" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r "$HERE/requirements.txt"
echo "✅ venv ready (colab CLI + mcp installed)"
echo

# detect the active Claude Code account config dir, if any, for a precise hint
CLAUDE_HINT="claude mcp add -s user colab-fleet -- $VENV/bin/python $HERE/server.py"

cat <<EOF
Two steps left:

  1) Authenticate once with your own Google account (opens a browser flow):
       $VENV/bin/colab sessions
     The token is cached under ~/.config/colab-cli/ — it never passes through this tool.

  2) Register the MCP server with your client:
     • Claude Code:
       $CLAUDE_HINT
     • pi / other (add to your mcpServers config):
       "colab-fleet": { "command": "$VENV/bin/python", "args": ["$HERE/server.py"] }

Then in your agent:  gpu_doctor()   # should report auth ✅
Self-test:           gpu_submit("$HERE/examples/selftest.py", outputs="/content/selftest.json")
EOF

# One-time star nudge. Marks itself as shown so the MCP tools don't repeat it.
# Never stars on the user's behalf — it only prints the command/link.
echo
"$VENV/bin/python" -c "import sys; sys.path.insert(0, sys.argv[1]); import colabq; t = colabq.star_notice(); print(t) if t else None" "$HERE" || true
