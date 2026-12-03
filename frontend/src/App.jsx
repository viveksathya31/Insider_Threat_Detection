
import { useEffect, useMemo, useState } from "react";
import {
  Activity, AlertTriangle, Bell, BrainCircuit,
  CalendarDays, CheckCircle2, ChevronRight,
  CircleHelp, Clock3, Database, FileSearch,
  LayoutDashboard, LoaderCircle, Search,
  ShieldAlert, ShieldCheck, Target, Users,
  X
} from "lucide-react";

import {
  ResponsiveContainer, BarChart, Bar, XAxis,
  YAxis, Tooltip, CartesianGrid, PieChart,
  Pie, Cell, LineChart, Line, Legend
} from "recharts";

import {
  getModels, getOverview, getIncidents,
  getIncidentDetails, getBenchmarks
} from "./api";

import "./App.css";

const COLORS = [
  "#ff3366", "#f59e0b", "#06b6d4",
  "#10b981", "#818cf8", "#64748b"
];

function formatPercent(value) {
  if (value === null || value === undefined) return "--";
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function MetricCard({ label, value, icon: Icon, note }) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <Icon size={19} />
      </div>
      <div className="metric-value">{value ?? "--"}</div>
      <div className="metric-note">{note}</div>
    </div>
  );
}

function SeverityBadge({ severity }) {
  const level = (severity || "UNKNOWN").toLowerCase();

  return (
    <span className={`severity ${level}`}>
      {severity || "UNKNOWN"}
    </span>
  );
}

export default function App() {
  const [model, setModel] = useState("14d");
  const [activePage, setActivePage] = useState("Overview");

  const [models, setModels] = useState([]);
  const [overview, setOverview] = useState(null);
  const [incidents, setIncidents] = useState([]);
  const [benchmarks, setBenchmarks] = useState([]);

  const [selectedIncident, setSelectedIncident] = useState(null);
  const [incidentDetails, setIncidentDetails] = useState(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [severityFilter, setSeverityFilter] = useState("ALL");

  useEffect(() => {
    getModels()
      .then((result) => {
        setModels(result.models || []);
      })
      .catch((err) => console.error("Models:", err));
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function loadDashboard() {
      setLoading(true);
      setError("");
      setSelectedIncident(null);
      setIncidentDetails(null);

      try {
        const [overviewData, incidentData, benchmarkData] =
          await Promise.all([
            getOverview(model),
            getIncidents(model, 50),
            getBenchmarks(model)
          ]);

        if (cancelled) return;

        setOverview(overviewData);
        setIncidents(incidentData.incidents || []);
        setBenchmarks(benchmarkData.benchmarks || []);
      } catch (err) {
        if (!cancelled) {
          setError(err.message);
          setOverview(null);
          setIncidents([]);
          setBenchmarks([]);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadDashboard();

    return () => {
      cancelled = true;
    };
  }, [model]);

  async function openIncident(incident) {
    setSelectedIncident(incident);
    setIncidentDetails(null);

    try {
      const details = await getIncidentDetails(
        incident.incident_id,
        model
      );
      setIncidentDetails(details);
    } catch (err) {
      console.error("Incident details:", err);
    }
  }

  const filteredIncidents = useMemo(() => {
    return incidents.filter((item) => {
      const matchesSearch =
        (item.user_id || "")
          .toLowerCase()
          .includes(search.toLowerCase()) ||
        (item.incident_id || "")
          .toLowerCase()
          .includes(search.toLowerCase());

      const matchesSeverity =
        severityFilter === "ALL" ||
        item.severity === severityFilter;

      return matchesSearch && matchesSeverity;
    });
  }, [incidents, search, severityFilter]);

  const kpi = overview?.kpi || {};
  const metadata = overview?.metadata || {};

  const relationData =
    incidentDetails?.relational_attribution ||
    selectedIncident?.relational_attribution ||
    [];

  const heatmapData =
    incidentDetails?.attention_heatmap ||
    selectedIncident?.attention_heatmap ||
    [];

  const modelInfo = models.find((item) => item.id === model);

  const navigation = [
    { name: "Overview", icon: LayoutDashboard },
    { name: "Threat Detection", icon: ShieldAlert },
    { name: "User Investigation", icon: Users },
    { name: "Temporal Analysis", icon: Activity },
    { name: "Explainability", icon: BrainCircuit },
    { name: "Benchmarks", icon: Target }
  ];

  return (
    <div className="app-shell">

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={25} />
          </div>
          <div>
            <h2>CYBER-GNN</h2>
            <span>FORENSIC SOC</span>
          </div>
        </div>

        <div className="nav-heading">WORKSPACE</div>

        <nav>
          {navigation.map((item) => (
            <button
              key={item.name}
              className={`nav-item ${
                activePage === item.name ? "active" : ""
              }`}
              onClick={() => setActivePage(item.name)}
            >
              <item.icon size={18} />
              <span>{item.name}</span>
              {activePage === item.name && (
                <ChevronRight size={16} />
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="dataset-status">
            <Database size={18} />
            <div>
              <strong>CERT r4.2</strong>
              <span>1,000 employees</span>
            </div>
          </div>
          <div className="system-status">
            <span className="status-dot" />
            API CONNECTION
            <span className="status-text">
              {error ? "OFFLINE" : loading ? "CHECKING" : "READY"}
            </span>
          </div>
        </div>
      </aside>

      <main className="main-content">

        <header className="topbar">
          <div>
            <div className="breadcrumb">SECURITY OPERATIONS / {activePage.toUpperCase()}</div>
            <h1>{activePage}</h1>
          </div>

          <div className="top-actions">
            <div className="model-switch">
              <button
                className={model === "14d" ? "selected" : ""}
                onClick={() => setModel("14d")}
              >
                14-Day Tactical
              </button>
              <button
                className={model === "60d" ? "selected" : ""}
                onClick={() => setModel("60d")}
              >
                60-Day Strategic
              </button>
            </div>

            <button className="icon-button" title="Notifications">
              <Bell size={19} />
            </button>
          </div>
        </header>

        {error && (
          <div className="error-banner">
            <AlertTriangle size={19} />
            <div>
              <strong>Backend API unavailable</strong>
              <p>{error}. Start the Python API server on port 8080
                and refresh this dashboard.</p>
            </div>
          </div>
        )}

        {loading && (
          <div className="loading-message">
            <LoaderCircle className="spin" />
            Loading forensic dashboard data...
          </div>
        )}

        {!loading && (
          <>
            <section className="welcome-row">
              <div>
                <p className="eyebrow">THREAT INTELLIGENCE OVERVIEW</p>
                <h2>Security Monitoring Center</h2>
                <p>
                  Monitor user behavior, identify suspicious
                  activities and investigate potential insider threats.
                </p>
              </div>

              <div className="model-label">
                <span className="status-dot" />
                {modelInfo?.name ||
                  (model === "14d" ? "14-Day Temporal GRU" : "60-Day Hierarchical GRU")}
              </div>
            </section>

            <section className="metrics-grid">
              <MetricCard
                label="Monitored Employees"
                value={kpi.total_monitored_users?.toLocaleString() || "--"}
                icon={Users}
                note="CERT r4.2 dataset"
              />

              <MetricCard
                label="Evaluation Days"
                value={kpi.evaluation_days ?? "--"}
                icon={CalendarDays}
                note="Behavior monitoring period"
              />

              <MetricCard
                label="Temporal PR-AUC"
                value={kpi.temporal_pr_auc?.toFixed(4) || "--"}
                icon={Activity}
                note="Precision-recall performance"
              />

              <MetricCard
                label="Temporal ROC-AUC"
                value={kpi.temporal_roc_auc?.toFixed(4) || "--"}
                icon={Target}
                note="Classification performance"
              />

              <MetricCard
                label="Precision @ 10"
                value={
                  kpi.precision_at_10 !== undefined
                    ? `${Number(kpi.precision_at_10).toFixed(1)}%`
                    : "--"
                }
                icon={ShieldCheck}
                note="Top 10 ranked alerts"
              />
            </section>

            <section className="content-grid">

              <div className="panel incident-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Incident Triage Queue</h3>
                    <p>Ranked suspicious user activities</p>
                  </div>
                  <span className="count-badge">
                    {incidents.length} incidents
                  </span>
                </div>

                <div className="table-controls">
                  <div className="search-box">
                    <Search size={16} />
                    <input
                      placeholder="Search user or incident..."
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                    />
                  </div>

                  <select
                    value={severityFilter}
                    onChange={(e) => setSeverityFilter(e.target.value)}
                  >
                    <option value="ALL">All severity</option>
                    <option value="CRITICAL">Critical</option>
                    <option value="HIGH">High</option>
                    <option value="MEDIUM">Medium</option>
                  </select>
                </div>

                <div className="table-wrapper">
                  <table>
                    <thead>
                      <tr>
                        <th>RANK</th>
                        <th>USER ID</th>
                        <th>DATE</th>
                        <th>SEVERITY</th>
                        <th>TEMPORAL RISK</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredIncidents.map((item) => (
                        <tr
                          key={item.incident_id}
                          onClick={() => openIncident(item)}
                        >
                          <td>#{item.rank}</td>
                          <td className="user-id">{item.user_id}</td>
                          <td>{item.calendar_date || `Day ${item.day}`}</td>
                          <td><SeverityBadge severity={item.severity} /></td>
                          <td>
                            <div className="risk-cell">
                              <span>
                                {formatPercent(item.temporal_risk)}
                              </span>
                              <div className="risk-track">
                                <div
                                  style={{
                                    width: `${Math.max(
                                      0,
                                      Math.min(100, Number(item.temporal_risk) * 100)
                                    )}%`
                                  }}
                                />
                              </div>
                            </div>
                          </td>
                          <td><ChevronRight size={16} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>

                  {filteredIncidents.length === 0 && (
                    <div className="empty-state">
                      No incidents match your filters.
                    </div>
                  )}
                </div>
              </div>

              <div className="panel benchmark-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Model Comparison</h3>
                    <p>Performance across modeling paradigms</p>
                  </div>
                  <Target size={19} />
                </div>

                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={benchmarks}
                      layout="vertical"
                      margin={{ left: 8, right: 15 }}
                    >
                      <CartesianGrid
                        stroke="#253246"
                        strokeDasharray="3 3"
                      />
                      <XAxis
                        type="number"
                        domain={[0, 1]}
                        tick={{ fill: "#94a3b8", fontSize: 10 }}
                      />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={115}
                        tick={{ fill: "#cbd5e1", fontSize: 10 }}
                      />
                      <Tooltip
                        contentStyle={{
                          background: "#111d2d",
                          border: "1px solid #334155",
                          color: "#fff"
                        }}
                      />
                      <Bar
                        dataKey="roc_auc"
                        name="ROC-AUC"
                        fill="#06b6d4"
                        radius={[0, 4, 4, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

            </section>

            <section className="panel lower-panel">
              <div className="panel-heading">
                <div>
                  <h3>Incident Forensic Explainability</h3>
                  <p>
                    Select an incident from the triage queue to
                    inspect its behavioral evidence.
                  </p>
                </div>
                <BrainCircuit size={21} />
              </div>

              {!selectedIncident ? (
                <div className="empty-state">
                  <FileSearch size={30} />
                  <p>Select an incident to view its forensic dossier.</p>
                </div>
              ) : (
                <div className="dossier">
                  <div className="dossier-header">
                    <div>
                      <span className="eyebrow">SELECTED INCIDENT</span>
                      <h3>{selectedIncident.incident_id}</h3>
                      <p>User: {selectedIncident.user_id}</p>
                    </div>
                    <button
                      className="close-button"
                      onClick={() => {
                        setSelectedIncident(null);
                        setIncidentDetails(null);
                      }}
                    >
                      <X size={18}/>
                    </button>
                  </div>

                  <div className="dossier-grid">
                    <div>
                      <h4>14-Day Attention Heatmap</h4>
                      <div className="heatmap">
                        {heatmapData.map((day, index) => (
                          <div
                            key={index}
                            className="heat-cell"
                            title={`${day.offset}: ${day.attention_share}%`}
                            style={{
                              background:
                                day.stage_color === "crimson"
                                  ? "#ff3366"
                                  : day.attention_share >= 15
                                    ? "#f59e0b"
                                    : "#164e63"
                            }}
                          >
                            <span>{day.offset}</span>
                            <strong>{Number(day.attention_share).toFixed(0)}%</strong>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div>
                      <h4>Relational Activity Attribution</h4>
                      <div className="chart-container attribution-chart">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart
                            data={relationData}
                            layout="vertical"
                            margin={{ left: 5, right: 15 }}
                          >
                            <XAxis
                              type="number"
                              tick={{ fill: "#94a3b8", fontSize: 10 }}
                            />
                            <YAxis
                              type="category"
                              dataKey="relation"
                              width={95}
                              tick={{ fill: "#cbd5e1", fontSize: 10 }}
                            />
                            <Tooltip
                              contentStyle={{
                                background: "#111d2d",
                                border: "1px solid #334155"
                              }}
                            />
                            <Bar dataKey="share_pct" name="Attribution %" radius={[0, 4, 4, 0]}>
                              {relationData.map((item, index) => (
                                <Cell
                                  key={index}
                                  fill={COLORS[index % COLORS.length]}
                                />
                              ))}
                            </Bar>
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  {!incidentDetails && (
                    <p className="loading-details">
                      Loading complete forensic dossier...
                    </p>
                  )}
                </div>
              )}
            </section>

            <footer>
              CYBER-GNN FORENSIC SOC · CMU CERT r4.2 ·
              {metadata.model_name || model} ·
              {metadata.generated_at || "Backend data"}
            </footer>
          </>
        )}
      </main>
    </div>
  );
}
