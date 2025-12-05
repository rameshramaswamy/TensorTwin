import pika
import json
import signal
import sys
import structlog
from src.config.settings import settings
import time
import msgpack
logger = structlog.get_logger()

class RabbitMQClient:
    def __init__(self, consumer_queue=None):
        self.consumer_queue = consumer_queue
        self.should_stop = False
        self.connection = None
        self.channel = None
        
        # Connect immediately
        self._connect()
        
        # Handle Docker SIGTERM for graceful shutdown
        signal.signal(signal.SIGTERM, self._signal_handler)
        signal.signal(signal.SIGINT, self._signal_handler)

    def _connect(self):
        """Establish connection with Retry Logic & DLQ Setup"""
        credentials = pika.PlainCredentials(settings.RABBITMQ_USER, settings.RABBITMQ_PASS)
        parameters = pika.ConnectionParameters(
            host=settings.RABBITMQ_HOST,
            port=settings.RABBITMQ_PORT,
            credentials=credentials,
            heartbeat=600,
            blocked_connection_timeout=300
        )
        self.connection = pika.BlockingConnection(parameters)
        self.channel = self.connection.channel()

        # 1. Declare Dead Letter Exchange (DLX)
        self.channel.exchange_declare(exchange=settings.DLX_EXCHANGE, exchange_type='direct', durable=True)

        if self.consumer_queue:
            self._setup_queue(self.consumer_queue)

    def _setup_queue(self, queue_name: str):
        """Declare Queue with DLQ arguments"""
        dlq_name = f"{queue_name}{settings.DLQ_SUFFIX}"
        
        # 2. Declare the Morgue (DLQ)
        self.channel.queue_declare(queue=dlq_name, durable=True)
        self.channel.queue_bind(exchange=settings.DLX_EXCHANGE, queue=dlq_name, routing_key=queue_name)

        # 3. Declare Main Queue with arguments pointing to DLX
        args = {
            'x-dead-letter-exchange': settings.DLX_EXCHANGE,
            'x-dead-letter-routing-key': queue_name
        }
        self.channel.queue_declare(queue=queue_name, durable=True, arguments=args)

    def _signal_handler(self, sig, frame):
        logger.info("🛑 Received Shutdown Signal. Finishing current task...")
        self.should_stop = True
        if self.channel:
            self.channel.stop_consuming()

    def publish(self, queue_name: str, message: dict):
        """Publish with persistence"""
        try:
            # Ensure queue exists before publishing
            self.channel.queue_declare(queue=queue_name, durable=True) 
            
            self.channel.basic_publish(
                exchange='',
                routing_key=queue_name,
                body=json.dumps(message),
                properties=pika.BasicProperties(
                    delivery_mode=2, # Persistent
                    content_type='application/msgpack'
                )
            )
        except Exception as e:
            logger.error("Publish failed", error=str(e))
            self._connect() # Reconnect try
            # Retry once
            self.channel.basic_publish(
                exchange='',
                routing_key=queue_name,
                body=json.dumps(message),
                properties=pika.BasicProperties(delivery_mode=2)
            )

    def consume(self, callback_func):
        """
        Enterprise Consumption Loop.
        callback_func(data: dict) -> bool (True=Ack, False=Nack)
        """
        self.channel.basic_qos(prefetch_count=1)
        
        logger.info("🚀 Worker Listening", queue=self.consumer_queue)

        for method, properties, body in self.channel.consume(self.consumer_queue, inactivity_timeout=1):
            if self.should_stop:
                break
            
            if not method:
                continue # Timeout, check stop flag loop

            try:
                data = msgpack.unpackb(body, raw=False)
                success = callback_func(data)
                
                if success:
                    self.channel.basic_ack(delivery_tag=method.delivery_tag)
                else:
                    # Nack with requeue=False sends to DLQ
                    logger.warning("Task failed logic. Sending to DLQ.", req_id=data.get('request_id'))
                    self.channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)
            
            except Exception as e:
                logger.error("Worker Crash", error=str(e))
                # Crash implies potential bad data -> DLQ
                self.channel.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

        logger.info("👋 Worker Shutdown Complete")
        self.connection.close()

    def consume_batch(self, callback_func, batch_size: int, timeout: float):
        """
        Enterprise Micro-Batching Loop.
        Collects messages until batch_size is reached OR timeout expires.
        passes List[dict] to callback.
        """
        self.channel.basic_qos(prefetch_count=batch_size * 2)
        
        logger.info(f"🚀 Worker Listening (Batch Size: {batch_size})", queue=self.consumer_queue)

        # Use the generator approach
        generator = self.channel.consume(self.consumer_queue, inactivity_timeout=timeout)
        
        batch_data = []
        batch_tags = [] # To Ack later

        last_flush = time.time()

        for method, properties, body in generator:
            # 1. Collect Message
            if method:
                try:
                    data = json.loads(body)
                    batch_data.append(data)
                    batch_tags.append(method.delivery_tag)
                except Exception:
                    # Malformed JSON -> Nack immediately
                    self.channel.basic_nack(method.delivery_tag, requeue=False)

            current_time = time.time()
            is_full = len(batch_data) >= batch_size
            is_timeout = (current_time - last_flush) >= timeout and len(batch_data) > 0

            # 2. Flush Condition
            if is_full or is_timeout:
                try:
                    # Process the whole batch at once
                    # Callback must return a list of booleans (Success/Fail) or single Bool
                    success = callback_func(batch_data)
                    
                    if success:
                        # Optimization: Batch Ack (Ack the highest tag)
                        self.channel.basic_ack(delivery_tag=batch_tags[-1], multiple=True)
                    else:
                        # Batch Nack (Requeue all if logic failed)
                        # In a refined system, you'd nack individual failures, 
                        # but RabbitMQ only supports batch Nack up to a tag.
                        self.channel.basic_nack(delivery_tag=batch_tags[-1], multiple=True, requeue=True)

                except Exception as e:
                    logger.error("Batch Processing Crash", error=str(e))
                    # Prevent poison pill loops - send to DLQ via Nack(requeue=False)
                    self.channel.basic_nack(delivery_tag=batch_tags[-1], multiple=True, requeue=False)
                
                # Reset
                batch_data = []
                batch_tags = []
                last_flush = current_time

            if self.should_stop:
                break