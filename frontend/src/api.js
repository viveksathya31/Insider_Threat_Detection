
const API_BASE = "http://localhost:8080";

async function request(endpoint, model = "14d") {
  const separator = endpoint.includes("?") ? "&" : "?";

  const response = await fetch(
    `${API_BASE}${endpoint}${separator}model=${model}`
  );

  if (!response.ok) {
    throw new Error(
      `API error ${response.status}: ${endpoint}`
    );
  }

  return response.json();
}

export const getModels = () =>
  request("/api/models");

export const getOverview = (model) =>
  request("/api/overview", model);

export const getIncidents = (model, limit = 20) =>
  request(`/api/incidents?limit=${limit}`, model);

export const getIncidentDetails = (incidentId, model) =>
  request(
    `/api/incidents/${encodeURIComponent(incidentId)}`,
    model
  );

export const getUsers = (model) =>
  request("/api/users", model);

export const getBenchmarks = (model) =>
  request("/api/benchmarks", model);

export const getUserDetails = (userId, model) =>
  request(
    `/api/users/${encodeURIComponent(userId)}`,
    model
  );
