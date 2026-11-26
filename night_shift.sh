
curl -s http://localhost:8100/warehouses
curl -s http://localhost:11434/api/version

nohup bash -c '
  set -e
  make eval-extraction > ~/pipeline.log 2>&1
  make eval-all >> ~/pipeline.log 2>&1
  sync
  sudo shutdown -h +2
' >/dev/null 2>&1 &
disown
