# Preview the documentation

Use `ddoc-site` to read the guides alongside the API reference generated from your checkout. You can open the site directly in a browser.

## Set up the tools

You need DMD, DUB and a local copy of `ddoc-site`. The generator is still in development. These commands assume its checkout is next to `dfft` and that you start in the dfft repository root.

Build the generator once and rebuild it when you update its checkout.

```sh
cd ../ddoc-site
dub build --compiler=dmd
cd ../dfft
```

Use the same Mir sources as the [documentation checks](../CONTRIBUTING.md#check-the-documentation). If you need them, these commands fetch the versions used in CI.

```sh
git clone --depth 1 --branch v3.22.5 https://github.com/libmir/mir-algorithm.git build/mir-algorithm
git clone --depth 1 --branch v1.7.4 https://github.com/libmir/mir-core.git build/mir-core
```

## Build the preview

On Windows, run this command in PowerShell.

```powershell
../ddoc-site/build/ddoc-site.exe build --output build/preview --import build/mir-algorithm/source --import build/mir-core/source
```

On Linux or macOS, run the following command.

```sh
../ddoc-site/build/ddoc-site build --output build/preview \
  --import build/mir-algorithm/source --import build/mir-core/source
```

If your Mir checkouts are elsewhere, change the two `--import` paths. To select a particular DMD executable, append `--compiler` followed by its absolute path.

Open `build/preview/index.html`. Press **/**, **Ctrl+K** or **⌘K** to search for a guide or API symbol.

## Update the site

Edit [ddoc-site.json](../ddoc-site.json) to add a guide or change the navigation order. The home page combines [the introduction](intro.html) with the [README](../README.md#get-started) starting at “Get started”.

After editing a guide or Ddoc comment, rerun the preview command with a new output directory, such as `build/preview-2`. The generator checks local links and leaves existing directories untouched. Run the documentation checks separately to compile and run the examples.
