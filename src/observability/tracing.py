"""
Distributed tracing and metrics for observability
"""
from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

# Initialize tracing
trace.set_tracer_provider(TracerProvider())
tracer = trace.get_tracer("advanced_rag_system")

# Initialize metrics
metric_reader = PeriodicExportingMetricReader(
    OTLPMetricExporter(endpoint="http://localhost:4317"),
    export_interval_millis=5000,
)
metrics.set_meter_provider(MeterProvider(metric_readers=[metric_reader]))
meter = metrics.get_meter("advanced_rag_system")

# Create metrics
query_counter = meter.create_counter(
    "rag_queries_total",
    description="Total number of queries processed"
)

quality_histogram = meter.create_histogram(
    "rag_quality_score",
    description="Quality scores of generated answers"
)

processing_time_histogram = meter.create_histogram(
    "rag_processing_time_ms",
    description="Processing time in milliseconds"
)

correction_counter = meter.create_counter(
    "rag_corrections_total",
    description="Total number of correction iterations"
)


def record_metrics(data: Dict[str, Any]):
    """Record metrics from query processing"""
    try:
        query_counter.add(1)
        
        if "quality_score" in data:
            quality_histogram.record(data["quality_score"])
        
        if "processing_time_ms" in data:
            processing_time_histogram.record(data["processing_time_ms"])
        
        if "correction_iterations" in data:
            correction_counter.add(data["correction_iterations"])
            
    except Exception as e:
        logger.error(f"Failed to record metrics: {e}")


def setup_tracing(jaeger_endpoint: str = None):
    """Setup distributed tracing"""
    try:
        if jaeger_endpoint:
            otlp_exporter = OTLPSpanExporter(endpoint=jaeger_endpoint)
            span_processor = BatchSpanProcessor(otlp_exporter)
            trace.get_tracer_provider().add_span_processor(span_processor)
            logger.info("Tracing setup completed")
    except Exception as e:
        logger.error(f"Failed to setup tracing: {e}")