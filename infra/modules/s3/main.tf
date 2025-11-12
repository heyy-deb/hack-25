# S3 Bucket for viral clip generation
resource "aws_s3_bucket" "viral_clip_bucket" {
  bucket = var.bucket_name

  tags = var.tags
}

# Enable versioning
resource "aws_s3_bucket_versioning" "viral_clip_bucket_versioning" {
  bucket = aws_s3_bucket.viral_clip_bucket.id
  versioning_configuration {
    status = "Enabled"
  }
}

# Enable server-side encryption
resource "aws_s3_bucket_server_side_encryption_configuration" "viral_clip_bucket_encryption" {
  bucket = aws_s3_bucket.viral_clip_bucket.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
    bucket_key_enabled = true
  }
}

# Block public access
resource "aws_s3_bucket_public_access_block" "viral_clip_bucket_pab" {
  bucket = aws_s3_bucket.viral_clip_bucket.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# S3 bucket policy for manual uploads to complete-movie folder
resource "aws_s3_bucket_policy" "viral_clip_bucket_policy" {
  bucket = aws_s3_bucket.viral_clip_bucket.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "AllowManualUploadsToCompleteMovie"
        Effect = "Allow"
        Principal = {
          AWS = [
            var.ec2_role_arn,
            # Add additional IAM users/roles here for manual uploads
          ]
        }
        Action = [
          "s3:PutObject",
          "s3:PutObjectAcl",
          "s3:GetObject"
        ]
        Resource = [
          "${aws_s3_bucket.viral_clip_bucket.arn}/complete-movie/*"
        ]
      },
      {
        Sid    = "AllowEC2FullAccess"
        Effect = "Allow"
        Principal = {
          AWS = var.ec2_role_arn
        }
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          aws_s3_bucket.viral_clip_bucket.arn,
          "${aws_s3_bucket.viral_clip_bucket.arn}/*"
        ]
      }
    ]
  })

  depends_on = [aws_s3_bucket_public_access_block.viral_clip_bucket_pab]
}

# S3 bucket notification for SQS
resource "aws_s3_bucket_notification" "viral_clip_bucket_notification" {
  bucket = aws_s3_bucket.viral_clip_bucket.id

  queue {
    queue_arn = var.sqs_queue_arn
    events    = ["s3:ObjectCreated:*"]
    filter_prefix = "complete-movie/"
  }

  depends_on = [var.sqs_queue_policy_dependency]
}

# Lifecycle configuration for initial-clips TTL (placeholder)
resource "aws_s3_bucket_lifecycle_configuration" "viral_clip_bucket_lifecycle" {
  bucket = aws_s3_bucket.viral_clip_bucket.id

  rule {
    id     = "initial-clips-ttl"
    status = "Enabled"

    filter {
      prefix = "initial-clips/"
    }

    expiration {
      days = var.initial_clips_ttl_days
    }

    noncurrent_version_expiration {
      noncurrent_days = var.initial_clips_ttl_days
    }
  }

  depends_on = [aws_s3_bucket_versioning.viral_clip_bucket_versioning]
}