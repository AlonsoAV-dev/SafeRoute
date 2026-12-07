import { Check, CircleHelp, Clock3, Gauge, Route, ShieldCheck, TrafficCone, TriangleAlert } from 'lucide-react'
import { RISK_LEVELS, formatPeriod, routeTitle, trafficPresentation } from '../lib/presentation'

const formatNumber = (value, decimals = 1) => Number(value).toLocaleString('es-PE', {
  maximumFractionDigits: decimals,
})

function RouteCard({ route, minutes, title, selected, onSelect }) {
  const score = Math.max(0, Math.min(100, (route.risk_average ?? route.risk_score) * 100))
  const risk = RISK_LEVELS[score >= 66 ? 'alto' : score >= 34 ? 'medio' : 'bajo']
  const traffic = trafficPresentation(route)
  const TrafficIcon = traffic?.state === 'jam' ? TriangleAlert : traffic?.state === 'slow' ? TrafficCone
    : traffic?.state === 'normal' ? Gauge : CircleHelp
  return <article className={`panel-card ${selected ? 'is-selected' : ''}`} aria-label={title}>
    <h3>{title}</h3>
    <dl className="panel-stats">
      <div><dt><Clock3 size={17} aria-hidden="true" />Tiempo estimado</dt>
        <dd>{minutes != null ? formatNumber(minutes) : '—'} <span>min</span></dd></div>
      <div><dt><Route size={17} aria-hidden="true" />Distancia</dt>
        <dd>{formatNumber(route.distance_km, 2)} <span>km</span></dd></div>
    </dl>
    <div className="route-risk-row">
      <span><ShieldCheck size={18} aria-hidden="true" />Riesgo estimado</span>
      <strong className="risk-pill" style={{ color: risk.textColor, background: risk.background }}>
        {risk.label} · {formatNumber(score)}/100
      </strong>
    </div>
    {traffic && <div className={`route-traffic-row traffic--${traffic.state}`}>
      <span><TrafficIcon size={18} aria-hidden="true" />Tráfico</span>
      <strong>{traffic.label}</strong>
      {traffic.coverage != null && traffic.coverage < 100 && <span className="traffic-coverage">
        Datos en el {traffic.coverage} % del recorrido
      </span>}
    </div>}
    <button type="button" className={`route-view-button ${selected ? 'is-active' : ''}`}
      aria-pressed={selected} onClick={onSelect}>
      {selected && <Check size={18} aria-hidden="true" />}{selected ? 'Seleccionada' : 'Seleccionar ruta'}
    </button>
  </article>
}

function InfoPanel({ safeRoute, traditionalRoute, safeMinutes, traditionalMinutes,
  routeMeta, routePreference, onRouteSelect }) {
  if (!safeRoute) return null
  const sameRoute = routeMeta?.misma_ruta === true
  const cards = sameRoute
    ? [{ key: 'safe', route: safeRoute, minutes: safeMinutes, title: 'Más corta' }]
    : [
        { key: 'safe', route: safeRoute, minutes: safeMinutes, title: routeTitle('safe', safeRoute, traditionalRoute) },
        ...(traditionalRoute ? [{ key: 'fast', route: traditionalRoute, minutes: traditionalMinutes, title: 'Más corta' }] : []),
      ]
  return <div className="info-panel" id="route-results" aria-live="polite">
    <div className="route-cards">
      {cards.map(({ key, ...card }) => <RouteCard key={key} {...card}
        selected={sameRoute || routePreference === key} onSelect={() => onRouteSelect(key)} />)}
    </div>
    {sameRoute && <p className="shared-route-note">Ambas opciones coinciden en este recorrido.</p>}
    <p className="result-period">Riesgo estimado · {formatPeriod(routeMeta?.periodo_prediccion)}</p>
  </div>
}

export default InfoPanel
