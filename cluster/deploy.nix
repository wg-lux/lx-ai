# Import with the site's approved settings as a NixOS module on the LX-Annotate host.
{
  target,
  job,
  api,
  kubeconfigFile,
  remoteNode ? null,
}:
{ config, ... }:
let
  local = config.networking.hostName;
  node = if target == "local" then local else remoteNode;
in
assert
  (target == "local" && remoteNode == null)
  || (target == "remote" && remoteNode != null && remoteNode != local);
assert !(job ? node) && job ? cpus;
{
  services.luxnix.lxAiLocal = {
    enable = true;
    cluster = {
      inherit api kubeconfigFile;
      job = import ./job.nix (job // { inherit node; });
    };
  };
}
