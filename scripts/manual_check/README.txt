FairLearn synthetic cross-laptop check

On a second Windows x64 laptop, install 64-bit CPython 3.11.0. A different
3.11 patch release changes the reference environment. Choose a short local
path (for example C:\fl-check) for the extracted package. The default
installation retrieves the 74 pinned packages from PyPI and verifies their
wheel hashes. Allow roughly 671 MB for the download plus space for the
expanded environment. The script creates its own virtual environment.

Open PowerShell in the folder containing FairLearn-LaptopCheck.zip and run

    Expand-Archive -LiteralPath .\FairLearn-LaptopCheck.zip -DestinationPath .\fl-check
    powershell.exe -NoProfile -File .\fl-check\Run-LaptopCheck.ps1

If PowerShell reports that the downloaded file is blocked, verify the
original ZIP's SHA-256 against the sender's value. Use Unblock-File on the
verified ZIP and extract again to a fresh folder. If organizational policy
requires signed scripts, follow your organization's normal approval process.

You can select the exact interpreter explicitly

    powershell.exe -NoProfile -File .\fl-check\Run-LaptopCheck.ps1 -PythonExe C:\Python311\python.exe

For an offline installation, copy the reference wheelhouse separately and add
    -Wheelhouse C:\path\to\wheels
to the PowerShell invocation. The lock validates the chosen wheel bytes.

The script verifies the transferred code and configs, validates installed
files/imports, and runs 37 full-recipe checks from a seeded synthetic dataset.
Keep the laptop awake until it finishes. It writes return.zip at the root of
the extracted folder and prints its full path. Send that ZIP to the first
laptop. It includes the peer's content-addressed full-recipes and environment
reports and all 37 stage directories under store/. The reports and configs
record local paths to document where Python and its packages were loaded.

If a check fails, read the last error. If return.zip exists, send it along
with that error. If a check stops before packaging, preserve the folder and
send the error. To start another run, extract into another empty folder.
