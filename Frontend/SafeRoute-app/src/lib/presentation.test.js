import test from 'node:test'
import assert from 'node:assert/strict'
import { routeTitle, trafficPresentation } from './presentation.js'

const vehicle = (states, coverage = .25) => ({
  mode: 'drive', traffic: { enabled: true, coverage_fraction: coverage },
  segments: states.map((traffic_state) => ({ traffic_state, traffic_known: true })),
})

test('caminar no presenta tráfico aunque existan datos vehiculares residuales', () => {
  assert.equal(trafficPresentation({ ...vehicle(['TRAFFIC_JAM']), mode: 'walk' }), null)
})

test('observaciones desconocidas y un proveedor desactivado no significan tráfico fluido', () => {
  const unknown = vehicle(['NORMAL'])
  unknown.segments[0].traffic_known = false
  assert.equal(trafficPresentation(unknown).state, 'unknown')
  assert.equal(trafficPresentation(vehicle([])).state, 'unknown')
  assert.equal(trafficPresentation({ ...vehicle(['NORMAL']), traffic: { enabled: false } }).state, 'unknown')
})

test('congestión alta tiene prioridad aunque otros tramos sean normales o lentos', () => {
  assert.equal(trafficPresentation(vehicle(['NORMAL', 'SLOW', 'TRAFFIC_JAM'])).state, 'jam')
  assert.equal(trafficPresentation(vehicle(['NORMAL', 'SLOW'])).state, 'slow')
})

test('tráfico normal con cobertura parcial solo describe los tramos observados', () => {
  assert.deepEqual(trafficPresentation(vehicle(['NORMAL'])), {
    state: 'normal', label: 'Fluido en tramos observados', coverage: 25,
  })
})

test('una alternativa solo se anuncia como menor riesgo cuando reduce la exposición estimada', () => {
  assert.equal(routeTitle('safe', { risk_total: 2 }, { risk_total: 4 }), 'Menor riesgo estimado')
  assert.equal(routeTitle('safe', { risk_total: 4 }, { risk_total: 4 }), 'Alternativa')
  assert.equal(routeTitle('safe', { risk_total: 5 }, { risk_total: 4 }), 'Alternativa')
})

test('la referencia por distancia se llama Más corta independientemente del tráfico', () => {
  assert.equal(routeTitle('fast', { risk_total: 5, duration_s: 600 }, { risk_total: 2, duration_s: 300 }), 'Más corta')
})

test('vehículo con riesgo general desactivado no anuncia una selección por menor riesgo', () => {
  assert.equal(routeTitle('safe', { mode: 'drive', risk_used_for_routing: false, risk_total: 1 }, { risk_total: 5 }), 'Distancia y tráfico')
  assert.equal(routeTitle('fast', { mode: 'drive', risk_used_for_routing: false, risk_total: 1 }, { risk_total: 5 }), 'Más corta')
})
