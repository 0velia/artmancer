# Helping with Artmancer

Thank you for wanting to! You don't have to write code. Telling how it runs on your graphics card helps just as much: [open an issue](../../issues/new/choose).

## What matters here

- **Zero setup.** Someone who has never heard of ComfyUI should get an image without a guide. If a feature needs something installed or explained, it isn't finished yet.
- **No Python** in the app. The scripts in `tools` only make test data.
- **A quiet screen.** What most people don't need stands under Advanced, and no option is there twice.
- **No models in the repository or the download.** The app links to their own pages.
- **Credit where it's due.** If you use someone's work, check that its licence allows it, add it to Settings, About (`crates/app/src/credits.rs`), and add its licence file to `tools/pack.ps1`. ComfyUI's own code is under the GPL, so please don't copy from it.

## Before you write code

Please open an issue first for anything larger than a small fix, so that nobody works for nothing. [How Artmancer is built](docs/for-developers.md) says where things are, and how to add an engine for other graphics cards.

Then, for the pull request:

- Keep it to one thing.
- Run `cargo test` and `cargo clippy --workspace --all-targets`. Neither needs a graphics card.
- Say which card you tried it on, or that you couldn't.
- If it changes the screen, add a picture.

Written with the help of an AI? That's fine, most of Artmancer was. But try it yourself first, and be able to say what it does.

Your contribution comes under the [Apache License 2.0](LICENSE), like the rest. The name and the logo stay as they are.
