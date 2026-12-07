#!/usr/bin/env bash
# User-level C toolchain for Triton/vLLM in WSL without sudo:
#   zig cc (pip package "ziglang") as the C compiler + CPython 3.12 headers from a uv-managed Python.
# Creates ~/specpath-env.sh, which run.sh sources.
set -euo pipefail
UV=~/.local/bin/uv
PY=~/venvs/specpath/bin/python
$PY -c "import ziglang" 2>/dev/null || $UV pip install --python $PY ziglang
$UV python install 3.12 >/dev/null
INC=$(ls -d ~/.local/share/uv/python/cpython-3.12*/include/python3.12 | head -1)
mkdir -p ~/bin
cat > ~/bin/zcc <<EOF
#!/usr/bin/env bash
exec $PY -m ziglang cc "\$@"
EOF
chmod +x ~/bin/zcc
cat > ~/specpath-env.sh <<EOF
export CC=\$HOME/bin/zcc
export C_INCLUDE_PATH=$INC\${C_INCLUDE_PATH:+:\$C_INCLUDE_PATH}
EOF
source ~/specpath-env.sh
# smoke test: compile a tiny Python C extension the way Triton does
d=$(mktemp -d)
printf '#include <Python.h>\nint f(void){return Py_IsInitialized();}\n' > "$d/t.c"
$CC -shared -fPIC -o "$d/t.so" "$d/t.c" && echo "compiler OK (headers: $INC)"
rm -rf "$d"
