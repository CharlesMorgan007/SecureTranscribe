#!/usr/bin/env python3
"""
Test script to demonstrate diarization issues with transcription segments.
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


def test_diarization_with_transcription_segments():
    """Test the diarization with a transcription that has segments."""
    from app.services.diarization_service import DiarizationService
    from app.core.database import get_database
    from app.models.transcription import Transcription

    # Initialize services
    diarization_service = DiarizationService()

    # Get database session
    db = get_database()
    session = next(db)

    try:
        logger.info("=== Testing diarization with mock transcription segments ===")

        # Create a mock transcription with segments (simulating rapid dialogue)
        transcription = Transcription(
            session_id="test_with_segments_" + str(int(time.time())),
            original_filename="stealth.mp3",
            file_path="/Users/cmorgan/Devel/Personal/SecureTranscribe/stealth.mp3",
            file_size=82184,
            file_duration=10.27,
            file_format="mp3",
            status="processing",
            whisper_model="base",
            pyannote_model="pyannote/speaker-diarization-3.1",
        )

        # Add mock transcription segments (simulating rapid dialogue)
        mock_segments = [
            {
                "start_time": 0.0,
                "end_time": 0.8,
                "text": "Who's there?",
                "confidence": 0.95,
                "speaker": "Unknown",
            },
            {
                "start_time": 0.9,
                "end_time": 1.7,
                "text": "It's me.",
                "confidence": 0.93,
                "speaker": "Unknown",
            },
            {
                "start_time": 1.8,
                "end_time": 2.5,
                "text": "What do you want?",
                "confidence": 0.91,
                "speaker": "Unknown",
            },
            {
                "start_time": 2.6,
                "end_time": 3.4,
                "text": "I need help.",
                "confidence": 0.94,
                "speaker": "Unknown",
            },
            {
                "start_time": 3.5,
                "end_time": 4.2,
                "text": "Help with what?",
                "confidence": 0.92,
                "speaker": "Unknown",
            },
            {
                "start_time": 4.3,
                "end_time": 5.1,
                "text": "The mission.",
                "confidence": 0.90,
                "speaker": "Unknown",
            },
            {
                "start_time": 5.2,
                "end_time": 6.0,
                "text": "What mission?",
                "confidence": 0.89,
                "speaker": "Unknown",
            },
            {
                "start_time": 6.1,
                "end_time": 6.9,
                "text": "The stealth operation.",
                "confidence": 0.88,
                "speaker": "Unknown",
            },
            {
                "start_time": 7.0,
                "end_time": 7.8,
                "text": "I'm in.",
                "confidence": 0.95,
                "speaker": "Unknown",
            },
            {
                "start_time": 7.9,
                "end_time": 8.7,
                "text": "Good, let's go.",
                "confidence": 0.93,
                "speaker": "Unknown",
            },
            {
                "start_time": 8.8,
                "end_time": 9.6,
                "text": "Ready when you are.",
                "confidence": 0.91,
                "speaker": "Unknown",
            },
            {
                "start_time": 9.7,
                "end_time": 10.27,
                "text": "Move out.",
                "confidence": 0.94,
                "speaker": "Unknown",
            },
        ]

        transcription.segments = mock_segments

        session.add(transcription)
        session.commit()
        session.refresh(transcription)

        logger.info(
            f"Created transcription with {len(transcription.segments)} segments"
        )
        logger.info("Initial speaker assignment:")
        for i, segment in enumerate(transcription.segments[:5]):
            logger.info(f"  Segment {i}: {segment['speaker']} - '{segment['text']}'")
        logger.info(f"  ... ({len(transcription.segments)} total segments)")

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
                logger.info("Updated speaker assignment:")
                for i, segment in enumerate(transcription.segments[:5]):
                    speakers_in_segments.add(segment.get("speaker", "Unknown"))
                    logger.info(
                        f"  Segment {i}: {segment['speaker']} - '{segment['text']}'"
                    )
                logger.info(f"  ... ({len(transcription.segments)} total segments)")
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
    test_diarization_with_transcription_segments()
