#!/usr/bin/env bash
# One-time Google Cloud setup for MS4: Cloud Run, Artifact Registry and keyless login for GitHub Actions (D24).
#
# Run it in Cloud Shell (console.cloud.google.com, terminal icon at the top right), in the project that owns the bucket:
#   bash setup_gcp.sh
#
# Safe to run twice: everything that already exists is kept. It creates no key file and prints no secret.
set -euo pipefail

REPO="theodorahaimoff/HSLU_HS26_MLOPS" # only workflows of this repository may log in
BUCKET="${GCS_BUCKET:-hslu-hs26-mlops-theodora}"
REGION="europe-west6"
AR_REPO="mlops"
PROJECT_ID="$(gcloud config get-value project 2>/dev/null)"

if [[ -z "$PROJECT_ID" || "$PROJECT_ID" == "(unset)" ]]; then
  echo "No project selected. Run: gcloud config set project <PROJECT_ID>" >&2
  exit 1
fi
if ! gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1; then
  echo "Bucket gs://$BUCKET is not reachable from project $PROJECT_ID. Wrong project or account?" >&2
  exit 1
fi
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
echo "Project $PROJECT_ID ($PROJECT_NUMBER), bucket $BUCKET"

echo "1/5 APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com iamcredentials.googleapis.com sts.googleapis.com iam.googleapis.com

echo "2/5 Image registry"
gcloud artifacts repositories describe "$AR_REPO" --location "$REGION" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$AR_REPO" --repository-format=docker --location="$REGION"

echo "3/5 Service accounts"
# pipeline: reads and writes the bucket · deployer: pushes images and deploys · ui: what the app runs as, read only
for name in mlops-pipeline mlops-deployer mlops-ui; do
  gcloud iam service-accounts describe "$name@$PROJECT_ID.iam.gserviceaccount.com" >/dev/null 2>&1 ||
    gcloud iam service-accounts create "$name" --display-name="$name"
done
PIPELINE_SA="mlops-pipeline@$PROJECT_ID.iam.gserviceaccount.com"
DEPLOY_SA="mlops-deployer@$PROJECT_ID.iam.gserviceaccount.com"
UI_SA="mlops-ui@$PROJECT_ID.iam.gserviceaccount.com"
sleep 10 # new accounts need a moment before they can get roles

echo "4/5 Permissions"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member="serviceAccount:$PIPELINE_SA" --role=roles/storage.objectAdmin >/dev/null
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member="serviceAccount:$DEPLOY_SA" --role=roles/storage.objectViewer >/dev/null
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member="serviceAccount:$UI_SA" --role=roles/storage.objectViewer >/dev/null
gcloud artifacts repositories add-iam-policy-binding "$AR_REPO" --location="$REGION" --member="serviceAccount:$DEPLOY_SA" --role=roles/artifactregistry.writer >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$DEPLOY_SA" --role=roles/run.admin --condition=None >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$UI_SA" --member="serviceAccount:$DEPLOY_SA" --role=roles/iam.serviceAccountUser >/dev/null

echo "5/5 Keyless login for GitHub Actions (Workload Identity Federation)"
gcloud iam workload-identity-pools describe github --location=global >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create github --location=global --display-name="GitHub Actions"
gcloud iam workload-identity-pools providers describe mlops-repo --location=global --workload-identity-pool=github >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools providers create-oidc mlops-repo \
    --location=global --workload-identity-pool=github \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition="assertion.repository == '$REPO'"
MEMBER="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"
for sa in "$PIPELINE_SA" "$DEPLOY_SA"; do
  gcloud iam service-accounts add-iam-policy-binding "$sa" --member="$MEMBER" --role=roles/iam.workloadIdentityUser >/dev/null
done

cat <<EOF

Done. Add these five values on GitHub: Settings > Secrets and variables > Actions > tab "Variables" > New repository variable

GCP_PROJECT_ID   $PROJECT_ID
WIF_PROVIDER     projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/mlops-repo
PIPELINE_SA      $PIPELINE_SA
DEPLOY_SA        $DEPLOY_SA
UI_SA            $UI_SA
EOF
