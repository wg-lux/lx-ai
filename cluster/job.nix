# Render only. References are supplied by the site's LuxNix configuration.
{
  image,
  namespace,
  runtimeConfig,
  trainingConfig,
  credentials,
  inputs,
  outputs,
  cpus ? 1,
  node ? null,
  memory ? "32Gi",
  deadlineSeconds ? 86400,
}:
assert builtins.match ".+@sha256:[0-9a-f]{64}" image != null;
assert builtins.isInt cpus && cpus > 0;
assert inputs != outputs;
assert
  node == null
  || (builtins.isString node && builtins.match "[a-z0-9]([a-z0-9.-]*[a-z0-9])?" node != null);
assert builtins.isInt deadlineSeconds && deadlineSeconds > 0;
let
  env = name: value: { inherit name value; };
  mount = name: mountPath: readOnly: { inherit name mountPath readOnly; };
  resources = {
    cpu = toString cpus;
    inherit memory;
    "nvidia.com/gpu" = 1;
  };
in
{
  apiVersion = "batch/v1";
  kind = "Job";
  metadata = {
    inherit namespace;
    generateName = "lx-ai-training-";
  };
  spec = {
    backoffLimit = 0;
    activeDeadlineSeconds = deadlineSeconds;
    template = {
      metadata.labels."app.kubernetes.io/component" = "lx-ai-training";
      spec = {
        nodeSelector = {
          "luxnix.org/compute" = "server";
          "luxnix.org/training" = "dedicated";
        }
        // (if node == null then { } else { "kubernetes.io/hostname" = node; });
        restartPolicy = "Never";
        automountServiceAccountToken = false;
        securityContext = {
          runAsNonRoot = true;
          seccompProfile.type = "RuntimeDefault";
        };
        containers = [
          {
            name = "trainer";
            inherit image;
            command = [
              "python"
              "-m"
              "lx_ai.training.container"
            ];
            args = [
              "--cpus"
              (toString cpus)
            ];
            securityContext = {
              allowPrivilegeEscalation = false;
              readOnlyRootFilesystem = true;
              capabilities.drop = [ "ALL" ];
            };
            resources = {
              requests = resources;
              limits = resources;
            };
            envFrom = [ { configMapRef.name = runtimeConfig; } ];
            env = [
              (env "DJANGO_ENV" "production")
              (env "DJANGO_SETTINGS_MODULE" "lx_ai.settings.settings_prod")
              (env "DB_BACKEND" "postgres")
              (env "DJANGO_DB_ENGINE" "django.db.backends.postgresql")
              (env "DJANGO_DB_SSLMODE" "verify-full")
              (env "DJANGO_DB_PASSWORD_FILE" "/run/secrets/lx-ai/password")
              (env "TRAINING_CONFIG_PATH" "/etc/lx-ai/training.yml")
              (env "DATA_DIR" "/inputs")
              (env "DJANGO_DATA_DIR" "/inputs")
              (env "DJANGO_CONF_DIR" "/etc/lx-ai")
              (env "DJANGO_FRAME_DIR" "/inputs/frames")
              (env "TRAINING_ROOT" "/inputs")
              (env "CHECKPOINTS_DIR" "/inputs/checkpoints")
              (env "RUNS_DIR" "/outputs")
              (env "BUCKET_SNAPSHOT_DIR" "/outputs")
              (env "OMP_NUM_THREADS" "1")
              (env "MKL_NUM_THREADS" "1")
              (env "OPENBLAS_NUM_THREADS" "1")
              (env "PYTHONDONTWRITEBYTECODE" "1")
            ]
            ++ [
              {
                name = "DJANGO_SECRET_KEY";
                valueFrom.secretKeyRef = {
                  name = credentials;
                  key = "django-secret-key";
                };
              }
            ];
            volumeMounts = [
              (mount "inputs" "/inputs" true)
              (mount "outputs" "/outputs" false)
              (mount "config" "/etc/lx-ai" true)
              (mount "credentials" "/run/secrets/lx-ai" true)
              (mount "shm" "/dev/shm" false)
              (mount "tmp" "/tmp" false)
            ];
          }
        ];
        volumes = [
          {
            name = "inputs";
            persistentVolumeClaim = {
              claimName = inputs;
              readOnly = true;
            };
          }
          {
            name = "outputs";
            persistentVolumeClaim.claimName = outputs;
          }
          {
            name = "config";
            configMap.name = trainingConfig;
          }
          {
            name = "credentials";
            secret.secretName = credentials;
          }
          {
            name = "shm";
            emptyDir = {
              medium = "Memory";
              sizeLimit = "2Gi";
            };
          }
          {
            name = "tmp";
            emptyDir = {
              medium = "Memory";
              sizeLimit = "1Gi";
            };
          }
        ];
      };
    };
  };
}
