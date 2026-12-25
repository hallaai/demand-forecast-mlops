# Infrastructure (Terraform)

Terraform provisions the **platform** so the application bundle has somewhere to deploy:

* `catalog` per environment (`dev_demand`, `prod_demand`) and schemas `raw`, `demand`
* a managed `landing` volume that the `sales_ingest` DLT pipeline reads from
* groups (`demand_engineers`, `demand_analysts`), the job's service principal and the
  `demand_service` group
* grants that match [`../databricks/governance.sql`](../databricks/governance.sql), as code

Split of responsibility:

| Layer | Tool | Changes when |
|---|---|---|
| Platform: catalog, schemas, groups, grants, volume, service principal | Terraform (`infra/`) | access or infrastructure changes |
| Application: job, DLT pipeline, notebooks | Databricks Asset Bundle (`databricks.yml`) | code changes |

```bash
cd infra
terraform init
terraform plan  -var-file=dev.tfvars
terraform apply -var-file=dev.tfvars     # then: databricks bundle deploy -t dev
terraform apply -var-file=prod.tfvars    # then: databricks bundle deploy -t prod
```

Not applied in this repo — there is no workspace here. The files show the intended layout; a
real deployment also needs a remote state backend (e.g. an S3/ADLS backend), omitted here.
