#!/bin/bash

# Update system
yum update -y

# Install CloudWatch agent
yum install -y amazon-cloudwatch-agent

# Install Docker (optional, for containerized applications)
yum install -y docker
systemctl start docker
systemctl enable docker

# Install Python 3 and pip (for application development)
yum install -y python3 python3-pip

# Install AWS CLI v2
curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip"
unzip awscliv2.zip
sudo ./aws/install
rm -rf aws awscliv2.zip

# Create application directory
mkdir -p /opt/${project_name}
chown ec2-user:ec2-user /opt/${project_name}

# Create CloudWatch agent configuration
cat > /opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json << 'EOF'
{
    "agent": {
        "metrics_collection_interval": 60,
        "run_as_user": "cwagent"
    },
    "logs": {
        "logs_collected": {
            "files": {
                "collect_list": [
                    {
                        "file_path": "/var/log/messages",
                        "log_group_name": "${log_group_name}",
                        "log_stream_name": "{instance_id}/system",
                        "timezone": "UTC"
                    },
                    {
                        "file_path": "/opt/${project_name}/app.log",
                        "log_group_name": "${log_group_name}",
                        "log_stream_name": "{instance_id}/application",
                        "timezone": "UTC"
                    }
                ]
            }
        }
    },
    "metrics": {
        "namespace": "${project_name}",
        "metrics_collected": {
            "cpu": {
                "measurement": [
                    "cpu_usage_idle",
                    "cpu_usage_iowait",
                    "cpu_usage_user",
                    "cpu_usage_system"
                ],
                "metrics_collection_interval": 60,
                "totalcpu": false
            },
            "disk": {
                "measurement": [
                    "used_percent"
                ],
                "metrics_collection_interval": 60,
                "resources": [
                    "*"
                ]
            },
            "diskio": {
                "measurement": [
                    "io_time"
                ],
                "metrics_collection_interval": 60,
                "resources": [
                    "*"
                ]
            },
            "mem": {
                "measurement": [
                    "mem_used_percent"
                ],
                "metrics_collection_interval": 60
            },
            "netstat": {
                "measurement": [
                    "tcp_established",
                    "tcp_time_wait"
                ],
                "metrics_collection_interval": 60
            },
            "swap": {
                "measurement": [
                    "swap_used_percent"
                ],
                "metrics_collection_interval": 60
            }
        }
    }
}
EOF

# Start CloudWatch agent
/opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
    -a fetch-config \
    -m ec2 \
    -s \
    -c file:/opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json

# Create a sample application log file
touch /opt/${project_name}/app.log
chown ec2-user:ec2-user /opt/${project_name}/app.log

# Create a simple startup script for the application
cat > /opt/${project_name}/startup.sh << 'EOF'
#!/bin/bash
# This script can be used to start your viral clip generation application
echo "$(date): Starting ${project_name} service" >> /opt/${project_name}/app.log
# Add your application startup commands here
EOF

chmod +x /opt/${project_name}/startup.sh
chown ec2-user:ec2-user /opt/${project_name}/startup.sh

# Create systemd service for the application (optional)
cat > /etc/systemd/system/${project_name}.service << 'EOF'
[Unit]
Description=${project_name} Service
After=network.target

[Service]
Type=simple
User=ec2-user
WorkingDirectory=/opt/${project_name}
ExecStart=/opt/${project_name}/startup.sh
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Enable the service (but don't start it yet - wait for application deployment)
systemctl daemon-reload
systemctl enable ${project_name}.service

# Log completion
echo "$(date): User data script completed" >> /var/log/user-data.log