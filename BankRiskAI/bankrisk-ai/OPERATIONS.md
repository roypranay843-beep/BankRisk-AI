# BankRisk AI operations

The Docker image contains the code and dependencies. The training service builds the models in a Docker-managed volume. Only after the checks pass does it move the candidate into the serving directory. FastAPI and Streamlit mount that volume read-only. They load the same files independently. The training data and row-level reports stay out of the source repository and image.

## First run on a development machine

Use Docker with Compose v2 and Linux x86-64 containers. Allow network access to Docker Hub, Debian, PyPI, PyTorch and UCI. From the BankRiskAI/bankrisk-ai project folder, use the following commands. On Windows, Start_Docker.bat automates the same process and reuses an existing trained volume.

```bash
docker compose --profile training config --quiet
docker compose build api
docker compose run --rm --no-deps train
docker compose up -d --no-build --wait --wait-timeout 150 api dashboard
docker compose exec -T -e DASHBOARD_URL=http://dashboard:8501 api python smoke.py
```

The last command checks API readiness, a fictional six-month request, rejection of a malformed five-month request, Streamlit health and the HTML response. The unit suite separately exercises interactive dashboard controls. Expect a PASS message from the smoke test.

- Dashboard at http://127.0.0.1:8501
- API explorer at http://127.0.0.1:8000/docs
- Health at http://127.0.0.1:8000/health

The ports bind only to the host loopback interface. Do not expose these unauthenticated research services to the internet.

## Stop or restart

Run `docker compose down` to stop services and retain models. Restart with `docker compose up -d --no-build --wait api dashboard`. Never commit the volume or private account outputs to Git. For a new training run, stop the old services first and choose a fresh project name by adding `-p bankrisk-v2` immediately after `docker compose` in each command. Rebuild after changing dependencies. A model volume should be paired with the code version that produced it.

## GitHub Actions

Keep the application in `BankRiskAI/bankrisk-ai` and place the workflow at the repository root. The workflow must be at `.github/workflows/ci.yml`. If your browser skips hidden folders, use GitHub's Add file → Create new file, enter the complete path and paste the workflow text. Preserve .dockerignore and .gitignore as well. Keep the repository private unless you choose otherwise.

The workflow triggers on pushes to main or master, pull requests and manual dispatch. For a manual run, open Actions → BankRisk model and Docker checks → Run workflow on the default branch. It needs a GitHub-hosted Linux runner and available Actions minutes. It has read-only repository permissions and needs no deployment secrets. The runner builds the image, runs training and tests, starts both services, verifies the published ports and removes its temporary containers and volume. It does not publish images, data or services.

Check the specific commit for a green run. Use the failed step's logs to diagnose problems. For local service failures run `docker compose ps -a` and `docker compose logs --tail 100 api dashboard`. An existing model directory prevents accidental overwrites. A failure to download the dataset or to verify its checksum stops training.

## Verification scope

Compose configuration and Actions workflow syntax were checked with Docker Compose and actionlint. The Python pipeline and local HTTP checks are separate from Docker engine execution. A successful build and a hosted CI run require a Docker-capable runner. Use the GitHub run log as evidence before claiming the pipeline has passed in CI.
