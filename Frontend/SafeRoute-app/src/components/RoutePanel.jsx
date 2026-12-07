import { BrainCircuit, CarFront, Footprints, MapPin, Route, Search, ShieldCheck, X } from 'lucide-react'
import { formatPeriod } from '../lib/presentation'

// Organiza origen, destino, preferencia y modelo, y muestra el estado de la consulta.
function RoutePanel({ originQuery, destinationQuery, selectionMode, geoLoading, geoStatus,
  routePreference, riskModel, models, modelsLoading, activeModel, status, error,
  onOriginQueryChange, onDestinationQueryChange, onClearLocation, onSelectionModeChange,
  onPreferenceChange, onRiskModelChange, onGeocode, onSubmit, travelMode, onTravelModeChange }) {
  const handleAddressKeyDown = (event, type) => {
    if (event.key !== 'Enter') return
    event.preventDefault()
    onGeocode(type)
  }
  const renderLocation = (type, title, value, onChange) => (
    <section className="route-step">
      <div className="step-heading location-heading">
        <label htmlFor={`location-${type}`}>{title}</label>
        <div className="location-actions">
        <button type="button" className={selectionMode === type ? 'location-action is-active' : 'location-action'}
          onClick={() => onSelectionModeChange((current) => current === type ? null : type)}
          aria-pressed={selectionMode === type} aria-label={`Elegir ${title.toLowerCase()} en el mapa`}
          title={`Elegir ${title.toLowerCase()} en el mapa`}>
          <MapPin size={20} aria-hidden="true" />
        </button>
        <button type="button" className="search-button" onClick={() => onGeocode(type)}
          disabled={geoLoading[type]} aria-label={`Buscar ${title.toLowerCase()}`} title={`Buscar ${title.toLowerCase()}`}>
          <Search size={20} aria-hidden="true" />
        </button>
        </div>
      </div>
      <div className="location-field">
        <span className={`dot ${type === 'origin' ? 'dot--green' : 'dot--red'}`} />
        <input id={`location-${type}`} value={value} onChange={(event) => onChange(event.target.value)}
          onKeyDown={(event) => handleAddressKeyDown(event, type)} placeholder="Escribe una dirección" />
        {value && <button type="button" className="icon-button" onClick={() => onClearLocation(type)}
          aria-label={`Limpiar ${title.toLowerCase()}`}><X size={16} /></button>}
      </div>
      {geoStatus[type] && <p className="inline-status" role="status">{geoStatus[type]}</p>}
    </section>
  )
  return (
    <aside className="route-panel" aria-label="Planificación de la ruta">
      <header className="panel-header">
        <div className="brand-mark"><ShieldCheck size={23} aria-hidden="true" /></div>
        <div><p className="panel-title">SafeRoute</p><h1>Planifica tu ruta</h1></div>
      </header>
      <form onSubmit={onSubmit} className="route-form">
        {renderLocation('origin', 'Origen', originQuery, onOriginQueryChange)}
        {renderLocation('destination', 'Destino', destinationQuery, onDestinationQueryChange)}
        <section className="route-step">
          <div className="step-heading"><strong>Cómo viajar</strong></div>
          <div className="toggle-buttons" role="group" aria-label="Cómo viajar">
            <button type="button" className={travelMode === 'walk' ? 'chip chip--active' : 'chip'}
              onClick={() => onTravelModeChange('walk')} aria-pressed={travelMode === 'walk'}>
              <Footprints size={20} aria-hidden="true" />A pie
            </button>
            <button type="button" className={travelMode === 'drive' ? 'chip chip--active' : 'chip'}
              onClick={() => onTravelModeChange('drive')} aria-pressed={travelMode === 'drive'}>
              <CarFront size={20} aria-hidden="true" />En vehículo
            </button>
          </div>
        </section>
        <section className="route-step">
          <div className="step-heading"><strong>Qué ruta elegir</strong></div>
          <div className="toggle-buttons" role="group" aria-label="Qué ruta elegir">
            <button type="button" className={routePreference === 'safe' ? 'chip chip--active' : 'chip'}
              onClick={() => onPreferenceChange('safe')} aria-pressed={routePreference === 'safe'}>
              {travelMode === 'walk' ? <ShieldCheck size={19} aria-hidden="true" /> : <CarFront size={19} aria-hidden="true" />}
              {travelMode === 'walk' ? 'Menor riesgo' : 'Distancia y tráfico'}
            </button>
            <button type="button" className={routePreference === 'fast' ? 'chip chip--active' : 'chip'}
              onClick={() => onPreferenceChange('fast')} aria-pressed={routePreference === 'fast'}>
              <Route size={19} aria-hidden="true" />Más corta
            </button>
          </div>
        </section>
        <details className="model-options">
          <summary><BrainCircuit size={18} aria-hidden="true" />Modelo de riesgo</summary>
          <label htmlFor="risk-model" className="sr-only">Modelo predictivo</label>
          <div className="model-selector">
            <BrainCircuit size={18} aria-hidden="true" />
            <select id="risk-model" value={riskModel} onChange={(event) => onRiskModelChange(event.target.value)}
              disabled={modelsLoading || status === 'loading'} aria-describedby="model-period">
              {models.map((model) => <option key={model.key} value={model.key} disabled={!model.available}>
                {model.name}{!modelsLoading && !model.available ? ' · No disponible' : ''}
              </option>)}
            </select>
          </div>
          <p className="model-period" id="model-period">
            {modelsLoading ? 'Consultando modelos…' : activeModel?.available
              ? `Predicción: ${formatPeriod(activeModel.prediction_period)}`
              : 'El modelo necesita predicciones disponibles para calcular rutas.'}
          </p>
        </details>
        <button type="submit" className="primary-button" aria-busy={status === 'loading'}
          disabled={status === 'loading' || modelsLoading || !activeModel?.available}>
          <Route size={20} aria-hidden="true" />
          {status === 'loading' ? 'Calculando ruta…' : 'Calcular ruta'}
        </button>
        {error && <p className="error-message" role="alert">{error}</p>}
      </form>
    </aside>
  )
}

export default RoutePanel
