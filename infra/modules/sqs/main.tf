# SQS Queue: movie-processer-queue
resource "aws_sqs_queue" "movie_processor_queue" {
  name = var.queue_name

  # Message retention period
  message_retention_seconds = var.message_retention_seconds

  # Visibility timeout
  visibility_timeout_seconds = var.visibility_timeout_seconds

  # Dead letter queue configuration
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.movie_processor_dlq.arn
    maxReceiveCount     = var.max_receive_count
  })

  tags = var.tags
}

# Dead Letter Queue
resource "aws_sqs_queue" "movie_processor_dlq" {
  name = "${var.queue_name}-dlq"

  message_retention_seconds = var.message_retention_seconds

  tags = merge(var.tags, {
    Type = "DeadLetterQueue"
  })
}

# SQS Queue Policy to allow S3 to send messages
resource "aws_sqs_queue_policy" "movie_processor_queue_policy" {
  queue_url = aws_sqs_queue.movie_processor_queue.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "AllowS3ToSendMessages"
        Effect = "Allow"
        Principal = {
          Service = "s3.amazonaws.com"
        }
        Action   = "sqs:SendMessage"
        Resource = aws_sqs_queue.movie_processor_queue.arn
        Condition = {
          ArnEquals = {
            "aws:SourceArn" = var.s3_bucket_arn
          }
        }
      },
      {
        Sid    = "AllowEC2ToReceiveMessages"
        Effect = "Allow"
        Principal = {
          AWS = var.ec2_role_arn
        }
        Action = [
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage",
          "sqs:GetQueueAttributes"
        ]
        Resource = aws_sqs_queue.movie_processor_queue.arn
      }
    ]
  })
}