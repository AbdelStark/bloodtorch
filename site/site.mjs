const summary = 'Tensors and neural-network inference in Blood, with names that follow PyTorch. Watch a small attention mask computed by its kernels in your browser.'

export default {
  name: 'bloodtorch',
  description: summary,
  ground: 'ink',
  warning: ['Pre-alpha and under construction.', 'The command line and the browser playground can generate text from SmolLM2-135M-Instruct. It is an independent project and is not affiliated with PyTorch.'],
  status: 'pre-alpha',
  nav: [['Attention', 'index.html#attention'], ['Playground', 'playground.html'], ['Docs', 'docs/index.html'], ['Status', 'docs/status.html']],
  copy: [
    ['site/demo/out/bloodtorch-site.wasm', 'demo/bloodtorch-site.wasm'],
    ['fixtures/lean/model.json', 'demo/model.json'],
  ],
  modules: ['demo/bloodtorch-site.wasm'],
  pages: [
    { file: 'index.html', out: 'index.html', title: 'bloodtorch: open weights, held to the light', className: 'landing', description: summary,
      css: ['theme.css', 'landing.css'], scripts: ['attention.mjs'] },
    { file: 'playground.html', out: 'playground.html', title: 'playground · bloodtorch', className: 'playground',
      description: 'Run SmolLM2-135M-Instruct in the browser with temperature, top-p, seed, and per-layer timings.',
      css: ['theme.css', 'playground.css'], scripts: ['playground.mjs'], nav: 'Playground' },
  ],
  docs: [
    { title: 'Guides', pages: [
      ['site/docs/index.md', 'index'], ['docs/guides/installation.md', 'installation'], ['site/docs/tensors.md', 'tensors'],
      ['docs/guides/modules.md', 'modules'], ['docs/guides/services.md', 'services'], ['docs/guides/loading.md', 'loading'],
      ['docs/guides/generation.md', 'generation'], ['docs/guides/cli.md', 'cli'], ['docs/guides/playground.md', 'playground'], ['docs/guides/wasm.md', 'wasm'],
      ['docs/guides/migration.md', 'migration'], ['site/docs/from-pytorch.md', 'from-pytorch'],
      ['site/docs/accuracy.md', 'accuracy'], ['docs/guides/lean-parity.md', 'lean-parity'], ['docs/development.md', 'development'], ['site/docs/demo.md', 'demo'], ['site/docs/status.md', 'status'],
      ['CONTRIBUTING.md', 'contributing'], ['SECURITY.md', 'security'],
    ] },
    { title: 'Specification', folder: 'docs/spec', out: 'spec' },
    { title: 'Design records', folder: 'docs/rfcs', out: 'rfcs' },
    { title: 'Reference', pages: [
      ['site/docs/api.md', 'api'], ['site/docs/benchmarks.md', 'benchmarks'],
      ['docs/error-codes.md', 'error-codes'], ['docs/effects.md', 'effects'], ['spec/README.md', 'lean-specification'], ['fixtures/README.md', 'fixtures'],
      ['bench/README.md', 'bench'], ['CHANGELOG.md', 'changelog'],
    ] },
  ],
}
