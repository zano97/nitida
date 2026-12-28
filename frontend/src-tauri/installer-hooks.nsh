; ---------------------------------------------------------------------------
; Nitida -- NSIS installer/uninstaller hooks
; Registered from tauri.conf.json  ->  bundle.windows.nsis.installerHooks
;
; WHY THIS FILE EXISTS
; v2.1.4 updates dead-ended on Windows. tauri-plugin-updater finishes
; install_inner() with std::process::exit(0), so tauri's RunEvent::Exit never
; fires and lib.rs never gets to call stop_backend(). nitida-backend.exe
; outlives the app it belonged to, keeps $INSTDIR\nitida-backend\*.dll open,
; and the new installer's `File` instructions cannot overwrite them -- the
; install section aborts and the machine collects one more orphan per attempt.
; Tauri's stock template already closes the GUI exe (see the map below) but
; knows nothing about the PyInstaller sidecar, so that kill has to come from
; here. This is also the only code path that can rescue a machine which
; ALREADY has the broken 2.1.4 on it, so prefer obvious over clever.
;
; WHERE WE LAND IN Tauri's installer.nsi (template 2.11.x, cli 2.11.3)
;    22  !include MUI2.nsh       -> LogicLib: ${If} ${Errors} ${FileExists} ...
;    26  !include "utils.nsh"    -> CheckIfAppIsRunning
;    35  !include "<this file>"  <-- TOP LEVEL. Nothing below exists yet.
;    39+ !define PRODUCTNAME / MAINBINARYNAME / INSTALLMODE / UNINSTKEY ...
;    73  Var PassiveMode
;    97  !addplugindir ...         -> nsis_tauri_utils.dll becomes callable
;   187  Page custom PageReinstall PageLeaveReinstall
;   470  !insertmacro MUI_LANGUAGE -> MUI emits .onGUIInit; LangStrings exist
;   477  Function .onInit        -> SetShellVarContext current + SetRegView 64
;   638  Section Install
;   642    !insertmacro NSIS_HOOK_PREINSTALL      <-- part A expands here
;   645    !insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" ...
;   776  Section Uninstall
;   779    !insertmacro NSIS_HOOK_PREUNINSTALL    <-- part A expands here
;   782    !insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" ...
;
; THE ONE NSIS RULE THAT MAKES THIS WORK
; NSIS stores a !macro body verbatim and expands it at !insertmacro time, not
; at !include time. So code INSIDE our macros may use ${PRODUCTNAME},
; ${MAINBINARYNAME}, ${INSTALLMODE}, ${UNINSTKEY}, $PassiveMode, the $(...)
; LangStrings and the nsis_tauri_utils plugin, even though every one of those
; is declared after line 35. Tauri leans on the same rule: utils.nsh is
; included at line 26 -- earlier than us -- and its CheckIfAppIsRunning uses
; ${INSTALLMODE} (defined at 45), ${PRODUCTNAME} (41) and $(appRunning) (470).
; Code OUTSIDE a macro (the Var and the Function at the bottom) gets none of
; that, which is why the stale-key cleanup hardcodes its registry path -- and
; why the macro re-checks that hardcoded key against the real ${UNINSTKEY} at
; compile time, so a rename fails the BUILD instead of shipping broken.
; ---------------------------------------------------------------------------

!define NITIDA_PRODUCTNAME "Nitida"
!define NITIDA_BACKENDEXE  "nitida-backend.exe"
!define NITIDA_BACKENDDIR  "nitida-backend"
!define NITIDA_UNINSTKEY   "Software\Microsoft\Windows\CurrentVersion\Uninstall\${NITIDA_PRODUCTNAME}"

; The GUI executable is deliberately NOT spelled out above. ${MAINBINARYNAME} is
; the CARGO crate name -- Cargo.toml says `name = "nitida"`, there is no [[bin]]
; and no mainBinaryName in tauri.conf.json, and since v2 the bundler no longer
; renames the binary to productName (installer.nsi:915 "We used to use product
; name as MAINBINARYNAME"). The shipped exe is therefore nitida.exe, lowercase,
; and a hardcoded "Nitida.exe" would only ever match because the plugin
; lowercases both sides. So the macros below use "${MAINBINARYNAME}.exe", the
; same way installer.nsi:645 does -- they are macro bodies, so the define is in
; scope by the time it matters.

; Markers for scripts/check-installer-hooks.sh, and for a Windows build with
; --verbose (makensis -V3) -- see BUILD.md. !warning and not !echo, because
; -V3 prints warnings but suppresses !echo output.
!warning "[nitida-hooks] installer-hooks.nsh included"

; ===========================================================================
; A. Close Nitida and every orphaned sidecar before any file is touched.
;    Inserted from both NSIS_HOOK_PREINSTALL and NSIS_HOOK_PREUNINSTALL, so
;    it takes a HOOKID. Labels are local to their section and the two copies
;    land in different ones, but spelling the id out keeps that obvious and
;    survives Tauri ever moving a hook.
; ===========================================================================
!macro NitidaStopProcesses HOOKID

  ; -- compile-time guards -------------------------------------------------
  ; These run when the macro is expanded, i.e. once Tauri's own !defines are
  ; in scope. If Tauri moves the !include, or the product is renamed, the
  ; build stops here with a readable message instead of shipping a hook that
  ; kills nothing and a cleanup that cleans the wrong key.
  !ifndef MAINBINARYNAME
    !error "[nitida-hooks] MAINBINARYNAME is undefined at hook expansion time - Tauri moved the installer_hooks !include or the hook insertion point. Re-read installer.nsi before touching this file."
  !endif
  !if "${UNINSTKEY}" != "${NITIDA_UNINSTKEY}"
    !error "[nitida-hooks] Tauri's UNINSTKEY is '${UNINSTKEY}' but installer-hooks.nsh hardcodes '${NITIDA_UNINSTKEY}'. NitidaDropStaleUninstallKey would clean the wrong key."
  !endif
  !if "${INSTALLMODE}" != "currentUser"
    !warning "[nitida-hooks] installMode is '${INSTALLMODE}', not currentUser: NitidaDropStaleUninstallKey only ever touches HKCU and is now a no-op. Revisit it."
  !endif
  !warning "[nitida-hooks] NitidaStopProcesses/${HOOKID} expanded (MAINBINARYNAME=${MAINBINARYNAME}, INSTALLMODE=${INSTALLMODE})"

  DetailPrint "Closing ${PRODUCTNAME}..."

  ; -- 1. ask, if there is anyone to ask ----------------------------------
  ; Tauri asks this same question three lines below us (CheckIfAppIsRunning),
  ; but by then the sidecar would already be dead -- a user who answers Cancel
  ; would be left with a live window and no backend. So we ask first and kill
  ; after, with Tauri's own policy and Tauri's own strings: silent installs
  ; never ask, and passive installs (/P -- the updater's mode) never ask.
  ; Once we have asked, the macro at :645 finds nothing running and is a
  ; silent no-op, so the user still sees exactly one prompt.
  !if "${INSTALLMODE}" == "currentUser"
    nsis_tauri_utils::FindProcessCurrentUser "${MAINBINARYNAME}.exe"
  !else
    nsis_tauri_utils::FindProcess "${MAINBINARYNAME}.exe"
  !endif
  Pop $0                                    ; 0 = running, 1 = not running
  ${If} $0 = 0
    IfSilent nitida_kill_${HOOKID} 0
    ; The LangStrings carry a literal {{product_name}} placeholder that the
    ; plugin substitutes at run time; this is Tauri's idiom, not handlebars.
    nsis_tauri_utils::StrReplace "$(appRunningOkKill)" "{{product_name}}" "${PRODUCTNAME}"
    Pop $1
    ${IfThen} $PassiveMode != 1 ${|} MessageBox MB_OKCANCEL "$1" IDOK nitida_kill_${HOOKID} IDCANCEL nitida_cancel_${HOOKID} ${|}
    Goto nitida_kill_${HOOKID}
    nitida_cancel_${HOOKID}:
      nsis_tauri_utils::StrReplace "$(appRunning)" "{{product_name}}" "${PRODUCTNAME}"
      Pop $1
      Abort "$1"
  ${EndIf}
  nitida_kill_${HOOKID}:

  ; -- 2. kill the GUI, then the sidecar ----------------------------------
  ; Order matters: the GUI owns the sidecar and would respawn it. Every result
  ; is popped and ignored on purpose -- 0 = killed, 1 = partially killed,
  ; 2 = nothing was running, and "nothing was running" is the normal case for
  ; a first install. No kill result may ever fail an install (the only thing
  ; here that stops one is the user's own Cancel, above).
  !if "${INSTALLMODE}" == "currentUser"
    nsis_tauri_utils::KillProcessCurrentUser "${MAINBINARYNAME}.exe"
    Pop $0
    Sleep 400

    ; The orphans. A machine can hold several -- one per failed 2.1.4 update.
    ; KillProcessCurrentUser kills every match in one snapshot; the second
    ; pass catches one the GUI was spawning as we killed it.
    nsis_tauri_utils::KillProcessCurrentUser "${NITIDA_BACKENDEXE}"
    Pop $0
    Sleep 400
    nsis_tauri_utils::KillProcessCurrentUser "${NITIDA_BACKENDEXE}"
    Pop $0
  !else
    nsis_tauri_utils::KillProcess "${MAINBINARYNAME}.exe"
    Pop $0
    Sleep 400
    nsis_tauri_utils::KillProcess "${NITIDA_BACKENDEXE}"
    Pop $0
    Sleep 400
    nsis_tauri_utils::KillProcess "${NITIDA_BACKENDEXE}"
    Pop $0
  !endif

  ; TerminateProcess returns before Windows has finished tearing the process
  ; down, and the ~600 DLLs of the one-dir sidecar stay locked until it has.
  ; Half a second on every install is cheaper than one failed `File`.
  Sleep 600

!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro NitidaStopProcesses "inst"

  ; -- 3. the engine of the version before --------------------------------
  ; An update only writes its own files: whatever the new engine does not have
  ; any more would stay for good (about 390 MB from 2.1.6 to 2.2.0), and the
  ; uninstaller does not know it either. The folder holds nothing of the user;
  ; the saved analyses are in $LOCALAPPDATA\one.nitida. A file that cannot be
  ; deleted now is overwritten later, so the error flag must not be seen.
  RMDir /r "$INSTDIR\${NITIDA_BACKENDDIR}"
  ClearErrors
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro NitidaStopProcesses "uninst"
!macroend

; ===========================================================================
; B. Drop an Add/Remove-Programs entry whose uninstaller is gone.
;    Symptom it fixes: delete %LOCALAPPDATA%\Nitida by hand, run setup.exe,
;    get "Already Installed" with no way forward.
; ===========================================================================
Var NitidaUninstPath

Function NitidaDropStaleUninstallKey
  ; MUI2 calls this from the .onGUIInit it generates (Interface.nsh:299-301),
  ; i.e. after Tauri's .onInit has run SetContext -- SetShellVarContext current
  ; and SetRegView 64 -- and before page 1 exists, so before PageReinstall
  ; (installer.nsi:187). That is the page a stale key dead-ends on:
  ; PageLeaveReinstall ExecWait's the recorded UninstallString, ExecWait fails
  ; because uninstall.exe is gone, ${Errors} forces the fake exit code 2,
  ; MessageBox "$(unableToUninstall)", Abort -- straight back to the same page.
  ; Silent installs never reach .onGUIInit, but they never show a page either,
  ; so they cannot hit that loop in the first place.
  ;
  ; HKCU ONLY, deliberately. installMode is currentUser, so Tauri writes this
  ; key through SHCTX == HKCU and PageReinstall reads it back the same way.
  ; What we leave alone, and why:
  ;   * HKLM -- this installer is RequestExecutionLevel user, so DeleteRegKey
  ;     there would silently fail anyway; an HKLM entry belongs to the WiX/MSI
  ;     build and PageReinstall's wix_loop is entitled to find it.
  ;   * Software\<Manufacturer>\Nitida (MANUPRODUCTKEY) -- it only remembers
  ;     the previous install directory. RestorePreviousInstallLocation uses it
  ;     to pre-fill $INSTDIR; nothing in PageReinstall depends on it, and
  ;     deleting it would make a repair forget a custom location.

  ClearErrors
  ReadRegStr $0 HKCU "${NITIDA_UNINSTKEY}" "UninstallString"
  ${If} ${Errors}
  ${OrIf} $0 == ""
    Return
  ${EndIf}

  ; Tauri writes it quoted: "C:\Users\me\AppData\Local\Nitida\uninstall.exe".
  ; StrCpy idioms, straight from the NSIS docs: `"" 1` copies from offset 1
  ; (drops the first character), `"" -1` copies the last character alone, and
  ; a bare `-1` copies everything but the last character. $0 and $2 alternate
  ; as the source so no StrCpy ever reads and writes the same variable.
  StrCpy $NitidaUninstPath $0
  StrCpy $1 $0 1
  ${If} $1 == '"'
    StrCpy $NitidaUninstPath $0 "" 1
  ${EndIf}
  StrCpy $1 $NitidaUninstPath "" -1
  ${If} $1 == '"'
    StrCpy $2 $NitidaUninstPath
    StrCpy $NitidaUninstPath $2 -1
  ${EndIf}

  ; The whole point: never touch a healthy installation. Remove the entry only
  ; when the uninstaller it names is genuinely missing from disk, which is
  ; exactly the state Windows cannot recover from on its own.
  ${IfNot} ${FileExists} "$NitidaUninstPath"
    DeleteRegKey HKCU "${NITIDA_UNINSTKEY}"
  ${EndIf}
FunctionEnd

!define MUI_CUSTOMFUNCTION_GUIINIT NitidaDropStaleUninstallKey
