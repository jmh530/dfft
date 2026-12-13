# Licensing and provenance · 2026-12-13

Contributors license their original dfft contributions under [BSD-3-Clause](../LICENSE) to the extent they hold copyright in them. The extracted kernel retains the original CmdStanD copyright notice. Keep both notices, the conditions and the disclaimer with source and reproduce them in binary distribution materials. Do not imply endorsement.

This technical inventory is for maintainers and does not provide legal advice. The proposed distribution is the native Phobos-only DUB library. No FFT implementation, header, binary, generated binding or translated test from another FFT package was added to its source. The original extraction was uncommitted. Preserve its historical messages as notes.

## Where the boundary lies

Studying a Fourier identity or a published algorithm guides an independent implementation. Copying or translating expressive code, documentation or test fixtures needs a separate rights and notice review. Here the radix-two base comes from CmdStanD. The additional math, tests and interfaces were implemented locally. Local oracle runs compare numbers. Local timing runs can additionally link libraries into private executables. Neither action gives permission to redistribute those programs. Bindings themselves can have terms separate from the linked library.

Do not ship the ignored build tree. The benchmark scripts reference separately obtained sources. Review any distributed harness that imports GPL bindings or links GPL software before including it in a release archive. Keep backend packages opt-in and isolated if pursued. Requiring one would affect every consumer. A separate DUB package, optional flag or dynamic loader does not by itself settle whether the resulting program is a combined work. Review both static and dynamic distribution and the terms covering each file with counsel if unclear.

## Findings

| Component | Evidence and practical decision |
|---|---|
| [FFTW](https://www.fftw.org/fftw3_doc/License-and-Copyright.html) | GPL-2.0-or-later. [MIT offers alternative commercial terms](https://www.fftw.org/faq/section1.html). Private comparison only. Before shipping a linked application assess GPL compatibility, corresponding source and notices, or obtain suitable alternative rights. |
| [dfftw3 manifest](https://github.com/henrygouk/dfftw3/blob/057c00cb7c687c935775d74bfce7fdaf21d64bb1/dub.json) | Declares “GPL-2.0 or later or proprietary” and requests fftw3, fftw3f and fftw3l. The retained binding has no visible separate grant in its source header. Clarify the proprietary option directly with its author. An FFTW license does not establish rights to this binding. Keep both external. |
| [KissFFT 131.2.0](https://github.com/mborgerding/kissfft/blob/131.2.0/COPYING) | Mark Borgerding, 2003–2010. [BSD-3-Clause](https://github.com/mborgerding/kissfft/blob/131.2.0/LICENSES/BSD-3-Clause). The experimental D declarations call a user-built C object. If vendoring or shipping binaries, preserve the copyright and full terms including disclaimer and non-endorsement. No C files bundled. |
| [Eigen 5.0.1](https://gitlab.com/libeigen/eigen/-/tree/5.0.1/unsupported/Eigen/src/FFT) and local eigen-d | The KISS-derived path carries MPL-2.0 and additional KISS notices. The local D module explicitly uses MPL-2.0 AND BSD-3-Clause. A port or extraction could retain both obligations. Review covered files and changes, notices and source availability under the [MPL FAQ](https://www.mozilla.org/en-US/MPL/2.0/FAQ/). Use as independent references. |
| [PocketFFT cpp](https://gitlab.mpcdf.mpg.de/mtr/pocketfft/-/tree/cpp) | BSD-3-Clause. Preserve the actual header's multiple notices and disclaimer if distributing. Independently compiled here. |
| [DUCC](https://pypi.org/project/ducc0/) | Project GPL-2.0-or-later. Selected FFT sources and internal dependencies also offer BSD-3-Clause. Check each header and its dependency closure at the pinned version before relying on that option. Survey only. |
| [Dplug FFT](https://github.com/AuburnSounds/Dplug/tree/master/fft/dplug/fft) | Inspected fft.d, fft_impl.d, pfft.d and package.d identify Boost 1.0. The broader package manifest and dependencies need separate review. No source reused. |
| Phobos, NumPy, SciPy and vendor APIs | Phobos ships with the D toolchain. NumPy and SciPy were API references only. No MKL, GPU runtime or vendor redistributables selected. Check their specific versions and terms if that changes. |

Before publication decide which experiments, if any, should accompany the native archive. In particular, keep the FFTW-linked experiments private pending that review. No new third-party license acceptance is required to build and test the native source.
