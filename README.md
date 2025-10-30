Get API key from: https://wandb.ai/authorize and set it up with:

```bash
export WANDB_API_KEY=<key>
docker compose up
```

---

Build docker image:

```bash
docker build -t dahoch/mlops-project2-glue-transformer .
docker image push dahoch/mlops-project2-glue-transformer
docker image pull dahoch/mlops-project2-glue-transformer
```
