# Platform infrastructure for the demand-forecast project.
#
# Terraform owns the *platform*: catalog, schemas, groups, the job's service principal,
# grants and the landing volume. The Databricks Asset Bundle (../databricks.yml) owns the
# *application*: the job, the DLT pipeline and the notebooks. Keeping them apart means a code
# change is a `bundle deploy` and never touches access control, and an access change is a
# `terraform apply` and never redeploys code.
#
# Not applied in this repo (no workspace); this shows the intended layout.

terraform {
  required_providers {
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.50"
    }
  }
}

variable "env" {
  description = "dev or prod"
  type        = string
}

variable "workspace_host" {
  type = string
}

provider "databricks" {
  host = var.workspace_host
}

locals {
  catalog = "${var.env}_demand"
}

# --- Catalog and schemas -----------------------------------------------------
resource "databricks_catalog" "demand" {
  name    = local.catalog
  comment = "Demand forecasting (${var.env})"
}

resource "databricks_schema" "raw" {
  catalog_name = databricks_catalog.demand.name
  name         = "raw"
  comment      = "Landing zone for raw weekly sales files"
}

resource "databricks_schema" "demand" {
  catalog_name = databricks_catalog.demand.name
  name         = "demand"
  comment      = "Bronze/silver/gold tables, forecasts and the registered model"
}

# --- Landing volume (the DLT pipeline reads from here) -----------------------
resource "databricks_volume" "landing" {
  name         = "landing"
  catalog_name = databricks_catalog.demand.name
  schema_name  = databricks_schema.raw.name
  volume_type  = "MANAGED"
  comment      = "Auto Loader source for sales_ingest"
}

# --- Groups and the job's service principal ----------------------------------
resource "databricks_group" "engineers" { display_name = "demand_engineers" }
resource "databricks_group" "analysts"  { display_name = "demand_analysts" }

resource "databricks_service_principal" "job" {
  display_name = "demand_service_${var.env}"
}

resource "databricks_group" "service" {
  display_name = "demand_service"
}

resource "databricks_group_member" "service_sp" {
  group_id  = databricks_group.service.id
  member_id = databricks_service_principal.job.id
}

# --- Grants (same policy as databricks/governance.sql, enforced as code) ------
resource "databricks_grants" "catalog" {
  catalog = databricks_catalog.demand.name
  grant {
    principal  = databricks_group.engineers.display_name
    privileges = var.env == "prod" ? ["USE_CATALOG"] : ["ALL_PRIVILEGES"]
  }
  grant {
    principal  = databricks_group.analysts.display_name
    privileges = ["USE_CATALOG"]
  }
  grant {
    principal  = databricks_group.service.display_name
    privileges = ["USE_CATALOG"]
  }
}

resource "databricks_grants" "demand_schema" {
  schema = "${databricks_catalog.demand.name}.${databricks_schema.demand.name}"
  grant {
    principal  = databricks_group.service.display_name
    privileges = ["USE_SCHEMA", "SELECT", "MODIFY", "CREATE_TABLE"]
  }
  grant {
    principal  = databricks_group.engineers.display_name
    privileges = ["USE_SCHEMA", "SELECT"]
  }
}
