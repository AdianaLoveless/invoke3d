# Building the Windows beta locally

Use a clean local Git checkout named **invoke3d**, Git and 64-bit CPython 3.12. Keep the repository, output and disposable Invoke test folders separate. These commands only create local files.

~~~powershell
py -3.12 -B tools\test_release.py
py -3.12 -B tools\build_release.py ..\Beta
py -3.12 -B tools\build_release.py ..\Beta-repeat
Get-FileHash ..\Beta*\invoke3d-*-windows-x64.zip -Algorithm SHA256
~~~

The two digests should match using the same Python and zlib builds. The builder takes the version from **CITATION.cff** and packages the committed snapshot of HEAD. It refuses a dirty tree, unknown file types, unexpected native binaries, a missing required file and a different build with the same filename. Review changes to the DLLs and their corresponding source before changing any digest. Review the Git history and staged content separately for private data and third-party material. The file filters only catch common mistakes.

The ZIP contains one **invoke3d** folder. Its **installer/pack.json** records SHA-256 for every payload file except itself. The companion **.zip.sha256** covers the complete archive. Keep the checksum alongside the ZIP. Only the distribution asset has this generated installation manifest. The Git source tree also carries these tools and the issue forms.

## Before sharing

1. Verify the release identifier, maintainer, GPL license, source notices, model terms, screenshot provenance and working links. Invoke schema versions stay at 1.2.0 for this beta.
2. Run the [offline checks and isolated Invoke manager test](../docs/BUILD.md). Recheck all ten templates when changing fields.
3. Extract the ZIP to an empty folder. Use **Install.cmd** with an isolated Invoke data folder and settings path. Check the installed payload against the manifest. Confirm setup refuses to overwrite existing nodes.
4. Run a Starter job, check the GLB, gallery and viewer, and list the exact hardware and optional paths exercised. Review the notes for known limitations and omitted tests.
5. Keep source, ZIP, checksum and release text together for review. Get the maintainer's approval before uploading anything. Release only the reviewed commit and its beta tag. Keep development folders, older test tags, models, caches and QA logs private.
