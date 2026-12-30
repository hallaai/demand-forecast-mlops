-- Unity Catalog grants for the demand-forecast project.
-- Access is granted to groups and to the job's service principal, never to individuals.

-- Prod catalog: engineers read, the service principal runs the job, analysts read results only.
GRANT USE CATALOG ON CATALOG prod_demand TO `demand_engineers`;
GRANT USE CATALOG ON CATALOG prod_demand TO `demand_analysts`;

GRANT USE SCHEMA, SELECT ON SCHEMA prod_demand.demand TO `demand_engineers`;
GRANT SELECT  ON TABLE prod_demand.demand.forecast_vs_actual TO `demand_analysts`;

-- The job runs as this service principal (set in databricks.yml run_as in a real deployment).
GRANT USE CATALOG ON CATALOG prod_demand TO `demand_service`;
GRANT USE SCHEMA, SELECT ON SCHEMA prod_demand.demand TO `demand_service`;
GRANT MODIFY ON TABLE prod_demand.demand.forecasts TO `demand_service`;
GRANT MODIFY ON SCHEMA prod_demand.demand TO `demand_service`;       -- base_forecasts, demand_paths, demand_quantiles, purchase_scenarios
GRANT CREATE TABLE ON SCHEMA prod_demand.demand TO `demand_service`;
GRANT SELECT ON TABLE prod_demand.demand.demand_quantiles TO `demand_analysts`;
GRANT SELECT ON TABLE prod_demand.demand.purchase_scenarios TO `demand_analysts`;

-- Model registry: only engineers can register or promote; the service principal only reads champion.
GRANT EXECUTE ON MODEL prod_demand.demand.demand_model TO `demand_service`;
GRANT ALL PRIVILEGES ON MODEL prod_demand.demand.demand_model TO `demand_engineers`;

-- Dev catalog: engineers have full control.
GRANT ALL PRIVILEGES ON CATALOG dev_demand TO `demand_engineers`;
