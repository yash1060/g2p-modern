# =============================================================================
# G2P-Modern Infrastructure — AWS (Terraform)
# =============================================================================
# Provisions the serverless event-driven architecture (Approach A):
#   - Lambda functions for harvesters and API
#   - SQS queue for decoupling
#   - OpenSearch domain
#   - S3 data lake bucket
#   - RDS Aurora PostgreSQL (serverless v2)
#   - EventBridge rules for scheduling
# =============================================================================

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  # Uncomment to use S3 backend for team collaboration:
  # backend "s3" {
  #   bucket = "your-tfstate-bucket"
  #   key    = "g2p-modern/terraform.tfstate"
  #   region = var.aws_region
  # }
}

provider "aws" {
  region = var.aws_region
}

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

variable "aws_region" {
  default = "us-east-1"
}

variable "environment" {
  default = "dev"
}

variable "opensearch_instance_type" {
  default = "t3.medium.search"
}

variable "openai_api_key" {
  sensitive = true
  default   = ""
}

locals {
  name_prefix = "g2p-modern-${var.environment}"
  common_tags = {
    Project     = "g2p-modern"
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

# ---------------------------------------------------------------------------
# S3 Data Lake Bucket
# ---------------------------------------------------------------------------

resource "aws_s3_bucket" "data_lake" {
  bucket = "${local.name_prefix}-data-lake"
  tags   = local.common_tags
}

resource "aws_s3_bucket_versioning" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# ---------------------------------------------------------------------------
# SQS Queue (harvester → normalizer)
# ---------------------------------------------------------------------------

resource "aws_sqs_queue" "harvest_queue" {
  name                       = "${local.name_prefix}-harvest.fifo"
  fifo_queue                 = true
  content_based_deduplication = true
  visibility_timeout_seconds = 900   # 15 min — match Lambda max timeout
  message_retention_seconds  = 86400 # 24h
  tags                       = local.common_tags
}

# ---------------------------------------------------------------------------
# OpenSearch Domain
# ---------------------------------------------------------------------------

resource "aws_opensearch_domain" "g2p" {
  domain_name    = "${local.name_prefix}-search"
  engine_version = "OpenSearch_2.13"

  cluster_config {
    instance_type  = var.opensearch_instance_type
    instance_count = 1  # scale to 3+ for prod
  }

  ebs_options {
    ebs_enabled = true
    volume_size = 50
    volume_type = "gp3"
  }

  encrypt_at_rest { enabled = true }
  node_to_node_encryption { enabled = true }

  domain_endpoint_options {
    enforce_https = true
    tls_security_policy = "Policy-Min-TLS-1-2-2019-07"
  }

  tags = local.common_tags
}

# ---------------------------------------------------------------------------
# RDS Aurora Serverless v2 (PostgreSQL)
# ---------------------------------------------------------------------------

resource "aws_rds_cluster" "g2p_meta" {
  cluster_identifier      = "${local.name_prefix}-meta"
  engine                  = "aurora-postgresql"
  engine_mode             = "provisioned"
  engine_version          = "15.4"
  database_name           = "g2p"
  master_username         = "g2padmin"
  master_password         = random_password.rds.result
  skip_final_snapshot     = true
  storage_encrypted       = true
  tags                    = local.common_tags

  serverlessv2_scaling_configuration {
    min_capacity = 0.5
    max_capacity = 4.0
  }
}

resource "aws_rds_cluster_instance" "g2p_meta" {
  cluster_identifier = aws_rds_cluster.g2p_meta.id
  instance_class     = "db.serverless"
  engine             = aws_rds_cluster.g2p_meta.engine
  engine_version     = aws_rds_cluster.g2p_meta.engine_version
}

resource "random_password" "rds" {
  length  = 32
  special = false
}

# ---------------------------------------------------------------------------
# Lambda IAM Role
# ---------------------------------------------------------------------------

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda_exec" {
  name               = "${local.name_prefix}-lambda-exec"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
  tags               = local.common_tags
}

resource "aws_iam_role_policy_attachment" "lambda_basic" {
  role       = aws_iam_role.lambda_exec.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# ---------------------------------------------------------------------------
# Lambda: Harvester (one per source, deployed via SAM / CDK in practice)
# ---------------------------------------------------------------------------

resource "aws_lambda_function" "harvester_civic" {
  function_name = "${local.name_prefix}-harvester-civic"
  role          = aws_iam_role.lambda_exec.arn
  package_type  = "Image"
  # image_uri   = "123456789.dkr.ecr.us-east-1.amazonaws.com/g2p-modern:latest"
  # Replace image_uri with your ECR image URI after docker push

  timeout     = 900
  memory_size = 512

  environment {
    variables = {
      OPENSEARCH_HOST  = aws_opensearch_domain.g2p.endpoint
      OPENSEARCH_PORT  = "443"
      SQS_QUEUE_URL    = aws_sqs_queue.harvest_queue.url
      OPENAI_API_KEY   = var.openai_api_key
      SOURCE           = "civic"
    }
  }

  tags = local.common_tags
}

# ---------------------------------------------------------------------------
# EventBridge — daily harvest schedule
# ---------------------------------------------------------------------------

resource "aws_cloudwatch_event_rule" "daily_harvest" {
  name                = "${local.name_prefix}-daily-harvest"
  schedule_expression = "cron(0 2 * * ? *)"  # 2 AM UTC daily
  tags                = local.common_tags
}

resource "aws_cloudwatch_event_target" "harvest_civic" {
  rule      = aws_cloudwatch_event_rule.daily_harvest.name
  target_id = "HarvestCivic"
  arn       = aws_lambda_function.harvester_civic.arn
}

resource "aws_lambda_permission" "eventbridge_civic" {
  statement_id  = "AllowEventBridgeInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.harvester_civic.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.daily_harvest.arn
}

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

output "opensearch_endpoint" {
  value = aws_opensearch_domain.g2p.endpoint
}

output "sqs_queue_url" {
  value = aws_sqs_queue.harvest_queue.url
}

output "data_lake_bucket" {
  value = aws_s3_bucket.data_lake.bucket
}

output "rds_endpoint" {
  value     = aws_rds_cluster.g2p_meta.endpoint
  sensitive = true
}
