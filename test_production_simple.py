#!/usr/bin/env python3
"""
Simple production test script to debug diarization issues.
Run this on the production server with avenge.wav.
"""

import sys
import os
import logging
import time
from pathlib import Path

# Add app directory to the path
sys.path.insert(0, str(Path(__file__).parent / "app"))

# Set up detailed logging
logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def main():
    """Test diarization on production server."""
    from app.services.diarization_service import DiarizationService
    from app.core.config import get_settings
    from app.core.database import get_database
    from app.models.transcription import Transcription

    # Log current configuration
    settings = get_settings()
    logger.info("=== PRODUCTION DIARIZATION DEBUG ===")
    logger.info(f"test_mode: {settings.test_mode}")
    logger.info(f"mock_gpu: {settings.mock_gpu}")
    logger.info(f"use_gpu: {settings.use_gpu}")
    logger.info(f"min_speaker_duration: {settings.min_speaker_duration}")
    logger.info(f"max_speakers: {settings.max_speakers}")
    logger.info(f"pyannote_model: {settings.pyannote_model}")

    # Initialize diarization service
    diarization_service = DiarizationService()
    logger.info(f"Device: {diarization_service.device}")

    # Check what type of pipeline we get
    try:
        diarization_service._load_pipeline()
        logger.info(f"Pipeline loaded: {type(diarization_service.pipeline).__name__}")

        # Check if it's mock or real
        if hasattr(diarization_service.pipeline, '__class__'):
            pipeline_class = diarization_service.pipeline.__class__.__module__
            logger.info(f"Pipeline module: {pipeline_class}")

            if 'mock' in pipeline_class.lower():
                logger.warning("USING MOCK PIPELINE - this explains single speaker detection!")
                logger.warning("Real PyAnnote model not loaded on production server")
            else:
                logger.info("USING REAL PYANNOTE PIPELINE")

    except Exception as e:
        logger.error(f"Pipeline loading failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Test with avenge.wav
    audio_path = "./avenge.wav"
    if not os.path.exists(audio_path):
        logger.error(f"Audio file not found: {audio_path}")
        return

    logger.info(f"Testing with audio file: {audio_path}")

    # Get audio info
    try:
        import librosa
        duration = librosa.get_duration(path=audio_path)
        logger.info(f"Audio duration: {duration:.2f} seconds")

        # Test a quick diarization
        logger.info("=== TESTING DIARIZATION ===")

        # Create mock transcription
        db = get_database()
        session = next(db)

        transcription = Transcription(
            session_id="prod_test_" + str(int(time.time())),
            original_filename="avenge.wav",
            file_path=audio_path,
            file_size=os.path.getsize(audio_path),
            file_duration=duration,
            file_format="wav",
            status="processing",
            whisper_model="base",
            pyannote_model=settings.pyannote_model,
        )

        # Add some mock segments
        mock_segments = []
        for i in range(10):
            start = i * 5.0
            end = min(start + 2.0, duration)
            mock_segments.append({
                "start_time": start,
                "end_time": end,
                "text": f"Mock segment {i+1}",
                "confidence": 0.9,
                "speaker": "Unknown",
            })

        transcription.segments = mock_segments
        session.add(transcription)
        session.commit()

        try:
            result = diarization_service.diarize_audio(audio_path, transcription, session)

            logger.info("=== DIARIZATION RESULTS ===")
            logger.info(f"Total speakers detected: {len(result.get('speakers', []))}")
            logger.info(f"Speaker segments created: {len(result.get('speaker_segments', []))}")

            speakers = result.get('speakers', [])
            if len(speakers) <= 1:
                logger.error("🔴 PROBLEM CONFIRMED: Only 1 speaker detected!")
                logger.error("This means the real PyAnnote model is not working properly")
                logger.error("")
                logger.error("LIKELY CAUSES:")
                logger.error("1. PyAnnote model authentication issues")
                logger.error("2. Audio quality problems")
                logger.error("3. Model configuration issues")
                logger.error("4. GPU/CUDA compatibility problems")
                logger.error("")
                logger.error("RECOMMENDED ACTIONS:")
                logger.error("1. Check HuggingFace token: export HUGGINGFACE_TOKEN=your_token")
                logger.error("2. Try different model: pyannote/speaker-diarization-2.1")
                logger.error("3. Force CPU mode: set CUDA_VISIBLE_DEVICES=''")
                logger.error("4. Check audio file quality and speaker separation")
            else:
                logger.info(f"✅ SUCCESS: {len(speakers)} speakers detected")
                logger.info(f"Speakers: {speakers}")

            session.close()

        except Exception as e:
            logger.error(f"Diarization test failed: {e}")
            import traceback
            traceback.print_exc()

    except Exception as e:
        logger.error(f"Audio analysis failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
```

Please run this script on your production server and share the output. This will tell us:

1. **Whether you're using mock or real PyAnnote pipeline**
2. **The exact configuration being used**
3. **How many speakers the real model detects**
4. **Any error messages that occur**

To run it on your production server:

```bash
cd /path/to/SecureTranscribe
source venv/bin/activate
python test_production_simple.py
```

This will help me determine if:
- The real PyAnnote model is loading properly
- There are authentication issues
- The GPU acceleration is working
- The audio quality is sufficient for speaker diarization

The fact that you're seeing `Speaker_SPEAKER_00` for all segments suggests the **real PyAnnote model is only detecting one speaker**, which is the core issue we need to debug on the production environment.
