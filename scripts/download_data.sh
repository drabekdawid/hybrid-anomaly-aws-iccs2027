#!/usr/bin/env bash
# Downloads the two public datasets into data/raw/ (about 250 MB for flaws.cloud).
set -euo pipefail
cd "$(dirname "$0")/.."
NAB=https://raw.githubusercontent.com/numenta/NAB/master
mkdir -p data/raw/nab data/raw/flaws
for f in ec2_cpu_utilization_24ae8d ec2_cpu_utilization_53ea38 ec2_cpu_utilization_5f5533 \
         ec2_cpu_utilization_77c1ca ec2_cpu_utilization_825cc2 ec2_cpu_utilization_ac20cd \
         ec2_cpu_utilization_c6585a ec2_cpu_utilization_fe7f93 ec2_disk_write_bytes_1ef3de \
         ec2_disk_write_bytes_c0d644 ec2_network_in_257a54 ec2_network_in_5abac7 \
         elb_request_count_8c0756 grok_asg_anomaly iio_us-east-1_i-a2eb1cd9_NetworkIn \
         rds_cpu_utilization_cc0c53 rds_cpu_utilization_e47b3b; do
  curl -fsSL "$NAB/data/realAWSCloudwatch/$f.csv" -o "data/raw/nab/$f.csv"
done
curl -fsSL "$NAB/labels/combined_windows.json" -o data/raw/nab/combined_windows.json
curl -fsSL https://summitroute.com/downloads/flaws_cloudtrail_logs.tar -o data/raw/flaws/flaws_cloudtrail_logs.tar
tar -xf data/raw/flaws/flaws_cloudtrail_logs.tar -C data/raw/flaws
