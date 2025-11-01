#!/usr/bin/env python3
"""
Test script to demonstrate diarization issues with the current system.
"""

import sys
import os
import logging
import time
from pathlib import Path

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent / "app"))

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def test_audio_files():
    """Test the diarization with the provided audio files."""
    from app.services.diarization_service import DiarizationService
    from app.services.transcription_service import TranscriptionService
    from app.core.database import get_database
    from app.models.transcription import Transcription

    # Initialize services
    diarization_service = DiarizationService()
    transcription_service = TranscriptionService()

    # Get database session
    db = get_database()
    session = next(db)

    try:
        # Test with stealth.mp3 (shorter file)
        logger.info("=== Testing diarization with stealth.mp3 ===")

        # Create a mock transcription for testing
        transcription = Transcription(
            session_id="test_stealth_" + str(int(time.time())),
            original_filename="stealth.mp3",
            file_path="/Users/cmorgan/Devel/Personal/SecureTranscribe/stealth.mp3",
            file_size=82184,
            file_duration=0,  # Will be detected
            file_format="mp3",
            status="processing",
            whisper_model="base",
            pyannote_model="pyannote/speaker-diarization-3.1",
        )

        # Get actual duration
        try:
            import librosa

            duration = librosa.get_duration(filename=transcription.file_path)
            transcription.file_duration = duration
            logger.info(f"Audio duration: {duration:.2f} seconds")
        except Exception as e:
            logger.error(f"Failed to get audio duration: {e}")
            return

        session.add(transcription)
        session.commit()
        session.refresh(transcription)

        # Perform diarization
        try:
            result = diarization_service.diarize_audio(
                transcription.file_path, transcription, session
            )

            logger.info(f"Diarization result: {result}")
            logger.info(
                f"Number of speakers detected: {len(result.get('speakers', []))}"
            )
            logger.info(f"Speakers: {result.get('speakers', [])}")
            logger.info(f"Speaker segments: {len(result.get('speaker_segments', []))}")

            # Check transcription segments after diarization
            session.refresh(transcription)
            logger.info(
                f"Transcription speakers assigned: {transcription.speakers_assigned}"
            )
            logger.info(f"Transcription num_speakers: {transcription.num_speakers}")

            if transcription.segments:
                speakers_in_segments = set()
                for segment in transcription.segments:
                    speakers_in_segments.add(segment.get("speaker", "Unknown"))
                logger.info(
                    f"Speakers in transcription segments: {speakers_in_segments}"
                )
            else:
                logger.info("No transcription segments found")

        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            import traceback

            traceback.print_exc()

        logger.info("\n" + "=" * 50 + "\n")

        # Test with avenge.wav (longer file)
        logger.info("=== Testing diarization with avenge.wav ===")

        transcription2 = Transcription(
            session_id="test_avenge_" + str(int(time.time())),
            original_filename="avenge.wav",
            file_path="/Users/cmorgan/Devel/Personal/SecureTranscribe/avenge.wav",
            file_size=838496,
            file_duration=0,
            file_format="wav",
            status="processing",
            whisper_model="base",
            pyannote_model="pyannote/speaker-diarization-3.1",
        )

        # Get actual duration
        try:
            duration = librosa.get_duration(filename=transcription2.file_path)
            transcription2.file_duration = duration
            logger.info(f"Audio duration: {duration:.2f} seconds")
        except Exception as e:
            logger.error(f"Failed to get audio duration: {e}")
            return

        session.add(transcription2)
        session.commit()
        session.refresh(transcription2)

        # Perform diarization
        try:
            result2 = diarization_service.diarize_audio(
                transcription2.file_path, transcription2, session
            )

            logger.info(f"Diarization result: {result2}")
            logger.info(
                f"Number of speakers detected: {len(result2.get('speakers', []))}"
            )
            logger.info(f"Speakers: {result2.get('speakers', [])}")
            logger.info(f"Speaker segments: {len(result2.get('speaker_segments', []))}")

            # Check transcription segments after diarization
            session.refresh(transcription2)
            logger.info(
                f"Transcription speakers assigned: {transcription2.speakers_assigned}"
            )
            logger.info(f"Transcription num_speakers: {transcription2.num_speakers}")

            if transcription2.segments:
                speakers_in_segments = set()
                for segment in transcription2.segments:
                    speakers_in_segments.add(segment.get("speaker", "Unknown"))
                logger.info(
                    f"Speakers in transcription segments: {speakers_in_segments}"
                )
            else:
                logger.info("No transcription segments found")

        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            import traceback

            traceback.print_exc()

    finally:
        session.close()


if __name__ == "__main__":
    test_audio_files()
