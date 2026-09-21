#!/usr/bin/env bash
# Compile-check frontend/src-tauri/installer-hooks.nsh without Windows.
#
# WHY THIS EXISTS: the hooks file is the only thing that can rescue a machine
# whose backend was stranded by a failed update, and a syntax error in it fails
# the whole Windows bundle. The CI build is not a usable check on its own —
# tauri-bundler runs makensis but prints NONE of its output (the log jumps
# straight from "Running makensis" to the next bundler step), so the `!warning`
# markers inside the hooks are invisible there. `makensis -PPO` runs the
# preprocessor only, which is exactly the phase where !macro / !insertmacro /
# !ifmacrodef / !error / !warning live, and it prints them.
#
# It also proves the two things a green Windows build does NOT: that the macros
# are actually PICKED UP (a name Tauri's !ifmacrodef does not recognise expands
# to nothing, silently and without error) and that the stale-key cleanup really
# is wired into .onGUIInit.
#
#   brew install makensis        # or: apt-get install nsis
#   scripts/check-installer-hooks.sh
#
# makensis on macOS can build the preprocessor but not the installer itself
# (std::bad_alloc in the code generator, even on a hello-world script), so this
# deliberately stops at -PPO. The real bundle is still only proven on Windows.
set -euo pipefail

cd "$(dirname "$0")/.."
HOOKS="frontend/src-tauri/installer-hooks.nsh"

if ! command -v makensis >/dev/null 2>&1; then
  echo "makensis not found — skipping (brew install makensis)" >&2
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# The hooks call nsis_tauri_utils, a Windows DLL that only exists inside the
# Tauri toolchain. Swap each call for a stub that leaves the same kind of value
# on the stack (2 = "no such process"), so the surrounding control flow, labels
# and Pop pairing are still checked.
python3 - "$HOOKS" "$WORK/hooks.nsh" <<'PY'
import re, sys
src = open(sys.argv[1], encoding="utf-8").read()
if any(ord(c) > 127 for c in src):
    sys.exit("installer-hooks.nsh must stay pure ASCII: NSIS reads an "
             "include with no BOM in the platform code page, so a stray em "
             "dash is a 'Bad text encoding' abort on one OS and mojibake on "
             "another.")
stub = lambda m: f'{m.group(1)}DetailPrint "STUB {m.group(2)}"\n{m.group(1)}Push 2'
open(sys.argv[2], "w").write(
    re.sub(r"^(\s*)nsis_tauri_utils::(\w+).*$", stub, src, flags=re.M))
PY

# The context Tauri's installer.nsi provides at the hook insertion points, with
# our real values. MAINBINARYNAME is the cargo crate name, hence lowercase.
cat > "$WORK/harness.nsi" <<'NSI'
Unicode true
!include MUI2.nsh
!include LogicLib.nsh
!include FileFunc.nsh

!define MANUFACTURER   "Zanotti Lab KU Leuven"
!define PRODUCTNAME    "Nitida"
!define MAINBINARYNAME "nitida"
!define INSTALLMODE    "currentUser"
!define UNINSTKEY      "Software\Microsoft\Windows\CurrentVersion\Uninstall\${PRODUCTNAME}"
!define MANUPRODUCTKEY "Software\${MANUFACTURER}\${PRODUCTNAME}"
Var PassiveMode

OutFile "harness.exe"
InstallDir "$LOCALAPPDATA\Nitida"

!include "hooks.nsh"

!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
LangString appRunning       ${LANG_ENGLISH} "{{product_name}} is running"
LangString appRunningOkKill ${LANG_ENGLISH} "{{product_name}} must close. OK?"

Section "Install"
  !ifmacrodef NSIS_HOOK_PREINSTALL
    !insertmacro NSIS_HOOK_PREINSTALL
  !endif
SectionEnd

Section "Uninstall"
  !ifmacrodef NSIS_HOOK_PREUNINSTALL
    !insertmacro NSIS_HOOK_PREUNINSTALL
  !endif
SectionEnd
NSI

cd "$WORK"
set +e
makensis -PPO harness.nsi > ppo.out 2> ppo.err
set -e

if grep -qiE "^(Error|.*Bad text encoding)" ppo.err; then
  echo "FAIL — the preprocessor rejected the hooks:" >&2
  cat ppo.err >&2
  exit 1
fi

fail=0
check() {  # check <what> <pattern> <file>
  if grep -qE "$2" "$3"; then
    echo "  ok    $1"
  else
    echo "  FAIL  $1" >&2
    fail=1
  fi
}

echo "installer-hooks.nsh:"
check "file is included"                  '\[nitida-hooks\] installer-hooks.nsh included'                  ppo.out
check "PREINSTALL hook expands"           'NitidaStopProcesses/inst expanded .*MAINBINARYNAME=nitida'       ppo.out
check "PREUNINSTALL hook expands"         'NitidaStopProcesses/uninst expanded .*MAINBINARYNAME=nitida'     ppo.out
check "kills run in both sections"        'nitida_kill_inst:'                                              ppo.out
check "kills in the uninstaller"          'nitida_kill_uninst:'                                            ppo.out
check "stale-key cleanup runs at GUI init" 'Call "NitidaDropStaleUninstallKey"'                            ppo.out

exit $fail
