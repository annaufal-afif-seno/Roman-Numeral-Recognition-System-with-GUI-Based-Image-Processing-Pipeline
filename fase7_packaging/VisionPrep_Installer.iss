; =============================================================================
; VisionPrep_Installer.iss
; =============================================================================
; Inno Setup Script untuk membuat installer profesional Vision Prep v1.0
;
; Inno Setup versi minimum: 6.2.0
; Download: https://jrsoftware.org/isdl.php
;
; Cara compile:
;   1. Install Inno Setup 6.x
;   2. Buka file ini dengan Inno Setup Compiler
;   3. Klik Build → Compile  (atau tekan F9)
;   4. Output: fase7_packaging\Output\VisionPrep_v1.0_Setup.exe
;
; Fitur installer yang dihasilkan:
;   - Wizard instalasi bergaya modern (SetupIconFile)
;   - Pilihan direktori instalasi oleh user
;   - Shortcut di Desktop & Start Menu (opsional)
;   - Uninstaller terintegrasi (Add/Remove Programs)
;   - Tidak memerlukan Python terinstall di mesin target
; =============================================================================

#define AppName      "Vision Prep"
#define AppVersion   "1.0.0"
#define AppPublisher "Vision Prep Team"
#define AppURL       "https://github.com/visionprep"
#define AppExeName   "VisionPrep.exe"
#define AppCopyright "Copyright (C) 2025 Vision Prep Team"
#define SourceExe    "..\dist\VisionPrep.exe"

[Setup]
; Nama produk & ID unik (GUID harus unik — generate di https://guidgenerator.com)
AppId                    = {{A3F7C2D1-5B8E-4F2A-9C0D-7E3B1A6D4F89}
AppName                  = {#AppName}
AppVersion               = {#AppVersion}
AppVerName               = {#AppName} {#AppVersion}
AppPublisher             = {#AppPublisher}
AppPublisherURL          = {#AppURL}
AppSupportURL            = {#AppURL}
AppUpdatesURL            = {#AppURL}
AppCopyright             = {#AppCopyright}

; Direktori instalasi default (dapat diubah user saat install)
DefaultDirName           = {autopf}\{#AppName}
DefaultGroupName         = {#AppName}

; Nama file output installer
OutputDir                = Output
OutputBaseFilename       = VisionPrep_v1.0_Setup

; Kompresi LZMA2 — rasio terbaik, cocok untuk distribusi
Compression              = lzma2/ultra64
SolidCompression         = yes
LZMAUseSeparateProcess   = yes

; Wizard style modern Windows 11
WizardStyle              = modern
WizardResizable          = no

; Tidak perlu elevasi admin jika install ke user folder
PrivilegesRequired       = lowest
PrivilegesRequiredOverridesAllowed = commandline dialog

; Versi Windows minimum: Windows 10 (untuk kompatibilitas)
MinVersion               = 10.0.17763

; Arsitektur target
ArchitecturesAllowed             = x64
ArchitecturesInstallIn64BitMode  = x64

; Tidak ada restart diperlukan
RestartIfNeededByRun     = no

; Tampilkan license (opsional — uncomment jika ada file LICENSE.txt)
; LicenseFile              = ..\LICENSE.txt

; Gambar bitmaps (opsional — uncomment jika ada file assets/)
; WizardImageFile          = ..\assets\wizard_banner.bmp
; WizardSmallImageFile     = ..\assets\wizard_icon.bmp

; Icon installer
; SetupIconFile            = ..\assets\visionprep.ico
; UninstallDisplayIcon     = {app}\{#AppExeName}

[Languages]
Name: "english";    MessagesFile: "compiler:Default.isl"
; Untuk bahasa Indonesia, tambahkan file Indonesian.isl ke folder Inno Setup

[Tasks]
; Opsi yang dapat dipilih user selama wizard
Name: "desktopicon";    Description: "Buat shortcut di &Desktop";          GroupDescription: "Shortcut tambahan:"; Flags: unchecked
Name: "quicklaunchicon"; Description: "Buat shortcut di &Quick Launch";    GroupDescription: "Shortcut tambahan:"; Flags: unchecked; OnlyBelowVersion: 6.1; Check: not IsAdminInstallMode

[Files]
; File executable utama Vision Prep (hasil PyInstaller --onefile)
Source: "{#SourceExe}";   DestDir: "{app}";  DestName: "{#AppExeName}";  Flags: ignoreversion

; README / dokumentasi (opsional)
; Source: "..\docs\VisionPrep_UserGuide.pdf";   DestDir: "{app}\docs";   Flags: ignoreversion
; Source: "..\README.md";                        DestDir: "{app}";        Flags: ignoreversion

; CATATAN: Karena menggunakan --onefile PyInstaller, semua library
; (NumPy, Matplotlib, Tkinter) sudah ter-embed dalam VisionPrep.exe
; Tidak perlu menyertakan DLL/wheel terpisah.

[Icons]
; Start Menu shortcut
Name: "{group}\{#AppName}";                DestPath: "{app}\{#AppExeName}"
Name: "{group}\Uninstall {#AppName}";      DestPath: "{uninstallexe}"

; Desktop shortcut (hanya jika user memilih task desktopicon)
Name: "{autodesktop}\{#AppName}";          DestPath: "{app}\{#AppExeName}";    Tasks: desktopicon

; Quick Launch shortcut (Windows XP/Vista)
Name: "{userappdata}\Microsoft\Internet Explorer\Quick Launch\{#AppName}"; DestPath: "{app}\{#AppExeName}";  Tasks: quicklaunchicon

[Run]
; Tawarkan untuk menjalankan aplikasi setelah instalasi selesai
FileName: "{app}\{#AppExeName}";
Description: "Jalankan {#AppName} sekarang";
Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Hapus folder output yang dibuat aplikasi saat uninstall
; (Folder ini dibuat oleh user, bukan installer — gunakan flag ifempty)
Type: dirifempty;   Name: "{app}"

[Registry]
; Daftarkan aplikasi ke Windows "Open With" (opsional)
Root: HKCU;  Subkey: "Software\VisionPrep";  ValueType: string;  ValueName: "InstallPath";  ValueData: "{app}";  Flags: uninsdeletekey

[Code]
// ── Custom Pascal script untuk validasi pre-install ──────────────────────────

function InitializeSetup(): Boolean;
// Dipanggil saat installer pertama kali dijalankan.
// Kembalikan False untuk membatalkan instalasi.
var
  ResultCode: Integer;
begin
  Result := True;

  // Periksa apakah Windows versi yang didukung
  if not IsWin64 then begin
    MsgBox(
      'Vision Prep memerlukan Windows 64-bit.' + #13#10 +
      'Sistem Anda menggunakan versi 32-bit yang tidak didukung.',
      mbError, MB_OK
    );
    Result := False;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    // Langkah setelah file disalin — bisa digunakan untuk konfigurasi awal
    // Contoh: buat folder output default di Documents
    // ForceDirectories(ExpandConstant('{userdocs}\VisionPrepOutput'));
  end;
end;
