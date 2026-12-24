# Third-Party Notices (Artmancer Windows-x64 AMD/Vulkan Release)

Artmancer itself is licensed under the **Apache License, Version 2.0** (see `LICENSE`).
This portable Windows-x64 AMD/Vulkan release distributes the following third-party components:

---

## 1. stable-diffusion.cpp
- **Upstream:** https://github.com/leejet/stable-diffusion.cpp
- **Pinned Commit:** `43c763e8e1ea88b6fa50a0fa32d420c58ae027ff`
- **Distributed Artifact:** `stable-diffusion.dll`
- **License:** MIT License

```text
MIT License

Copyright (c) 2023 leejet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. ggml (Submodule of stable-diffusion.cpp)
- **Upstream:** https://github.com/ggml-org/ggml
- **Pinned Commit:** `26f3353cd91d165d3668419079b8e79e33454747`
- **Distributed Artifact:** Statically linked into `stable-diffusion.dll`
- **License:** MIT License (Copyright (c) 2023-2024 The ggml authors)

---

## 3. Bundled Third-Party Libraries in stable-diffusion.cpp
`stable-diffusion.dll` statically incorporates helper libraries from `stable-diffusion.cpp/thirdparty`:
- `stb_image.h`, `stb_image_resize.h`, `stb_image_write.h` (MIT / Public Domain)
- `json.hpp` (nlohmann/json, MIT License)
- `miniz.h`, `zip.c`, `zip.h` (MIT / Unlicense)
- `darts.h` (BSD-3-Clause, see `LICENSE.darts_clone.txt` in `stable-diffusion.cpp`)

---

## 4. Microsoft Visual C++ Redistributable Runtime DLLs
- **Distributed Artifacts:** `msvcp140.dll`, `msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`
- **Origin:** Microsoft Visual Studio Build Tools (`VC\Redist\MSVC\...\x64\`)
- **License:** Microsoft Software License Terms (Visual Studio Redistributable Files, app-local deployment permitted)

---

## 5. System / Driver Dependencies (Not Bundled)
- `vulkan-1.dll`: Provided by the system's Vulkan ICD Loader / AMD GPU Driver.
- `KERNEL32.dll`, `ADVAPI32.dll`, `USER32.dll`, `GDI32.dll`, `SHELL32.dll`, `OLE32.dll`, UCRT (`api-ms-win-crt-*.dll`): Windows OS system libraries.
