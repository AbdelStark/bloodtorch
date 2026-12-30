// What build.mjs needs to know about this project.
import { render } from './markdown.mjs'

const summary = 'Tensors and neural-network inference in Blood, with names that follow PyTorch. Watch a small attention mask computed by its kernels in your browser.'

export default {
  name: 'bloodtorch',
  description: summary,
  ground: 'ink',
  warning: ['Pre-alpha and under construction.', 'bloodtorch cannot generate text yet. It is an independent project and is not affiliated with PyTorch.'],
  status: 'pre-alpha',
  nav: [['Attention', 'index.html#attention'], ['Docs', 'docs/index.html'], ['Status', 'docs/status.html']],
  copy: [
    ['site/demo/out/bloodtorch-site.wasm', 'demo/bloodtorch-site.wasm'],
    ['fixtures/lean/model.json', 'demo/model.json'],
  ],
  modules: ['demo/bloodtorch-site.wasm'],
  // The snippet is a file of the demo package, so it compiles or the site does not build.
  values: (read) => ({
    snippet: render('```blood\n' + read('site/demo/snippet.blood').split('\n').slice(2).join('\n').trim() + '\n```', { link: (h) => h, highlight: true }).html,
  }),
  pages: [
    { file: 'index.html', out: 'index.html', title: 'bloodtorch: open weights, held to the light', className: 'landing', description: summary,
      css: ['theme.css', 'landing.css'], scripts: ['attention.mjs'] },
  ],
  docs: [
    { title: 'Guides', pages: [
      ['site/docs/index.md', 'index'], ['docs/development.md', 'development'], ['site/docs/tensors.md', 'tensors'],
      ['docs/guides/modules.md', 'modules'], ['docs/guides/loading.md', 'loading'], ['site/docs/from-pytorch.md', 'from-pytorch'],
      ['site/docs/accuracy.md', 'accuracy'], ['site/docs/demo.md', 'demo'], ['site/docs/status.md', 'status'],
      ['CONTRIBUTING.md', 'contributing'], ['SECURITY.md', 'security'],
    ] },
    { title: 'Specification', folder: 'docs/spec', out: 'spec' },
    { title: 'Design records', folder: 'docs/rfcs', out: 'rfcs' },
    { title: 'Reference', pages: [
      ['docs/error-codes.md', 'error-codes'], ['spec/README.md', 'lean-specification'], ['fixtures/README.md', 'fixtures'],
      ['bench/README.md', 'bench'], ['CHANGELOG.md', 'changelog'],
    ] },
  ],
}
