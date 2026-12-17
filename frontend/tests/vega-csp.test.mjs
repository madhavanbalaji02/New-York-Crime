// Charts render with eval disabled, as the site's CSP requires (no 'unsafe-eval').
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { parse, View } from 'vega'
import { expressionInterpreter } from 'vega-interpreter'
import { compile } from 'vega-lite'

test('a chat chart with expressions renders through vega-interpreter without Function()', async () => {
  const spec = compile({
    data: { values: [{ month: 1, n: 3 }, { month: 2, n: 9 }] },
    mark: 'bar',
    transform: [{ calculate: 'datum.n * 2', as: 'twice' }],
    encoding: {
      x: { field: 'month', type: 'ordinal', axis: { labelExpr: "['Jan','Feb'][datum.value - 1]" } },
      y: { field: 'twice', type: 'quantitative' },
      tooltip: [{ field: 'n', type: 'quantitative' }],
    },
  }).spec
  const RealFunction = globalThis.Function
  globalThis.Function = function () {
    throw new Error('eval used: the CSP would block this')
  }
  try {
    const view = new View(parse(spec, null, { ast: true }), {
      expr: expressionInterpreter,
      renderer: 'none',
    })
    const svg = await view.toSVG()
    assert.match(svg, /<svg/)
    assert.match(svg, />Feb</)
    view.finalize()
  } finally {
    globalThis.Function = RealFunction
  }
})
