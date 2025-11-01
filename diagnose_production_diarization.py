#!/usr/bin/env python3
"""
Diagnostic script to troubleshoot production diarization issues.
Run this on the production server with avenge.wav to get detailed logs.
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


def diagnose_production_diarization():
    """Comprehensive diagnosis of production diarization issues."""
    from app.services.diarization_service import DiarizationService
    from app.services.transcription_service import TranscriptionService
    from app.core.database import get_database
    from app.models.transcription import Transcription
    from app.core.config import get_settings

    # Log configuration details
    settings = get_settings()
    logger.info("=== PRODUCTION DIARIZATION DIAGNOSIS ===")
    logger.info(f"Settings:")
    logger.info(f"  - test_mode: {settings.test_mode}")
    logger.info(f"  - mock_gpu: {settings.mock_gpu}")
    logger.info(f"  - use_gpu: {settings.use_gpu}")
    logger.info(f"  - min_speaker_duration: {settings.min_speaker_duration}")
    logger.info(f"  - max_speakers: {settings.max_speakers}")
    logger.info(f"  - pyannote_model: {settings.pyannote_model}")

    # Initialize services
    logger.info("\n=== INITIALIZING SERVICES ===")
    diarization_service = DiarizationService()
    logger.info(f"  - DiarizationService initialized")
    logger.info(f"  - Device: {diarization_service.device}")
    logger.info(f"  - Pipeline loaded: {diarization_service.pipeline is not None}")

    if diarization_service.pipeline:
        # Check if it's the real pipeline or mock
        pipeline_type = type(diarization_service.pipeline).__name__
        logger.info(f"  - Pipeline type: {pipeline_type}")
        if hasattr(diarization_service.pipeline, "__class__"):
            logger.info(
                f"  - Pipeline class: {diarization_service.pipeline.__class__.__module__}"
            )

    # Get database session
    db = get_database()
    session = next(db)

    try:
        logger.info("\n=== TESTING WITH REAL AUDIO FILE ===")

        # Check if avenge.wav exists
        audio_path = "/Users/cmorgan/Devel/Personal/SecureTranscribe/avenge.wav"
        if not os.path.exists(audio_path):
            logger.error(f"Audio file not found: {audio_path}")
            # Try current directory
            audio_path = "./avenge.wav"
            if not os.path.exists(audio_path):
                logger.error(f"Audio file not found in current directory: {audio_path}")
                return

        logger.info(f"Using audio file: {audio_path}")

        # Get audio info
        import librosa

        try:
            duration = librosa.get_duration(path=audio_path)
            logger.info(f"Audio duration: {duration:.2f} seconds")

            # Load a small sample to check audio characteristics
            waveform, sample_rate = librosa.load(audio_path, sr=16000, duration=30.0)
            logger.info(f"Sample rate: {sample_rate}")
            logger.info(f"Waveform shape: {waveform.shape}")
            logger.info(f"Waveform dtype: {waveform.dtype}")
            logger.info(f"Audio RMS: {float(waveform.std()):.4f}")
            logger.info(f"Audio max: {float(waveform.max()):.4f}")
            logger.info(f"Audio min: {float(waveform.min()):.4f}")

        except Exception as e:
            logger.error(f"Failed to analyze audio: {e}")
            return

        # Create transcription for testing
        transcription = Transcription(
            session_id="diag_avenge_" + str(int(time.time())),
            original_filename="avenge.wav",
            file_path=audio_path,
            file_size=os.path.getsize(audio_path),
            file_duration=duration,
            file_format="wav",
            status="processing",
            whisper_model="base",
            pyannote_model=settings.pyannote_model,
        )

        # Add a simple segment structure for testing
        test_segments = []
        current_time = 0.0
        segment_duration = 3.0  # 3 second segments

        while current_time < duration:
            end_time = min(current_time + segment_duration, duration)
            test_segments.append(
                {
                    "start_time": current_time,
                    "end_time": end_time,
                    "text": f"Test segment at {current_time:.1f}s",
                    "confidence": 0.9,
                    "speaker": "Unknown",
                }
            )
            current_time = end_time

        transcription.segments = test_segments
        session.add(transcription)
        session.commit()
        session.refresh(transcription)

        logger.info(
            f"Created transcription with {len(transcription.segments)} segments"
        )
        logger.info(f"Transcription session_id: {transcription.session_id}")

        # Test diarization step by step
        logger.info("\n=== STEP 1: LOADING DIARIZATION PIPELINE ===")

        try:
            diarization_service._load_pipeline()
            logger.info("✅ Pipeline loaded successfully")

            if diarization_service.pipeline:
                pipeline_type = type(diarization_service.pipeline).__name__
                logger.info(f"Pipeline type after loading: {pipeline_type}")

        except Exception as e:
            logger.error(f"❌ Pipeline loading failed: {e}")
            import traceback

            traceback.print_exc()
            return

        logger.info("\n=== STEP 2: CONVERTING AUDIO ===")

        try:
            wav_path = diarization_service.audio_processor.convert_to_wav(audio_path)
            logger.info(f"✅ Audio converted to: {wav_path}")

            # Get converted audio info
            conv_duration = librosa.get_duration(path=wav_path)
            logger.info(f"Converted audio duration: {conv_duration:.2f} seconds")

        except Exception as e:
            logger.error(f"❌ Audio conversion failed: {e}")
            import traceback

            traceback.print_exc()
            return

        logger.info("\n=== STEP 3: PERFORMING DIARIZATION ===")

        try:
            # Load audio for diarization
            waveform, sample_rate = librosa.load(
                wav_path, sr=diarization_service.sample_rate, mono=True
            )
            duration = len(waveform) / sample_rate
            logger.info(f"Loaded audio for diarization: {duration:.2f}s")

            # Check minimum duration
            min_duration = 1.0
            if duration < min_duration:
                logger.warning(f"Audio too short: {duration:.2f}s < {min_duration}s")
                return

            waveform_tensor = torch.from_numpy(waveform).float().unsqueeze(0)
            logger.info(f"Waveform tensor shape: {waveform_tensor.shape}")

            # Perform diarization
            logger.info("Calling diarization pipeline...")

            import warnings

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=r".*std\(\): degrees of freedom is <= 0.*"
                )

                diarization_result = diarization_service.pipeline(
                    {"waveform": waveform_tensor, "sample_rate": sample_rate},
                    num_speakers=None,
                    min_speakers=1,
                    max_speakers=settings.max_speakers,
                )

            logger.info("✅ Diarization completed")
            logger.info(f"Result type: {type(diarization_result)}")

            if hasattr(diarization_result, "itertracks"):
                # Count tracks and segments
                segments = list(diarization_result.itertracks(yield_label=True))
                logger.info(f"Number of segments: {len(segments)}")

                speakers = set()
                for segment, track, speaker in segments:
                    speakers.add(f"Speaker_{speaker}")
                    logger.debug(
                        f"  Segment: {segment.start:.2f}-{segment.end:.2f} -> {speaker}"
                    )

                logger.info(f"Speakers detected: {speakers}")
                logger.info(f"Unique speaker count: {len(speakers)}")

                # Show segment details
                for i, (segment, track, speaker) in enumerate(
                    segments[:10]
                ):  # Show first 10
                    duration = segment.end - segment.start
                    logger.info(
                        f"  {i + 1:2d}: {segment.start:6.2f}-{segment.end:6.2f} ({duration:5.2f}s) -> Speaker_{speaker}"
                    )

            else:
                logger.error(
                    f"Unexpected diarization result type: {type(diarization_result)}"
                )

        except Exception as e:
            logger.error(f"❌ Diarization failed: {e}")
            import traceback

            traceback.print_exc()
            return

        logger.info("\n=== STEP 4: PROCESSING DIARIZATION RESULT ===")

        try:
            # Extract speaker segments using the existing method
            from pyannote.core import Annotation

            if not isinstance(diarization_result, Annotation):
                logger.error(
                    f"Diariation result is not an Annotation: {type(diarization_result)}"
                )
                return

            speaker_segments = []
            speakers = set()
            speaker_durations = {}

            min_duration_filter = diarization_service.min_speaker_duration
            logger.info(
                f"Filtering segments with minimum duration: {min_duration_filter}s"
            )

            for segment, track, speaker in diarization_result.itertracks(
                yield_label=True
            ):
                start_time = segment.start
                end_time = segment.end
                duration = end_time - start_time

                logger.debug(
                    f"Processing segment: {start_time:.3f}-{end_time:.3f} ({duration:.3f}s) -> {speaker}"
                )

                if duration < min_duration_filter:
                    logger.debug(
                        f"  -> Filtering out (too short: {duration:.3f}s < {min_duration_filter}s)"
                    )
                    continue

                segment_data = {
                    "speaker": f"Speaker_{speaker}",
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration": duration,
                }
                speaker_segments.append(segment_data)
                speakers.add(f"Speaker_{speaker}")

                if f"Speaker_{speaker}" not in speaker_durations:
                    speaker_durations[f"Speaker_{speaker}"] = 0
                speaker_durations[f"Speaker_{speaker}"] += duration

                logger.debug(f"  -> Added segment: {segment_data}")

            logger.info(f"After filtering:")
            logger.info(f"  - Total segments: {len(speaker_segments)}")
            logger.info(f"  - Unique speakers: {speakers}")
            logger.info(f"  - Speaker durations: {speaker_durations}")

            if len(speakers) <= 1:
                logger.warning("⚠️  ONLY ONE SPEAKER DETECTED - THIS IS THE PROBLEM!")
                logger.warning("This suggests:")
                logger.warning("  1. Audio has only one speaker")
                logger.warning("  2. PyAnnote model failed to detect multiple speakers")
                logger.warning(
                    "  3. Audio quality issues preventing speaker separation"
                )
                logger.warning("  4. Model configuration issues")
            else:
                logger.info(f"✅ Multiple speakers detected: {len(speakers)}")

        except Exception as e:
            logger.error(f"❌ Result processing failed: {e}")
            import traceback

            traceback.print_exc()
            return

        logger.info("\n=== STEP 5: MATCHING SPEAKERS ===")

        try:
            speaker_matches = diarization_service._match_speakers(
                transcription.file_path, speaker_segments, session
            )
            logger.info(f"Speaker matches: {speaker_matches}")

        except Exception as e:
            logger.error(f"❌ Speaker matching failed: {e}")
            import traceback

            traceback.print_exc()

        logger.info("\n=== STEP 6: UPDATING TRANSCRIPTION ===")

        try:
            diarization_service._update_transcription_speakers(
                transcription, speaker_segments, speaker_matches
            )
            logger.info("✅ Updated transcription speakers")

        except Exception as e:
            logger.error(f"❌ Transcription update failed: {e}")
            import traceback

            traceback.print_exc()
            return

        logger.info("\n=== FINAL RESULTS ===")

        # Refresh from database
        session.refresh(transcription)

        logger.info(
            f"Transcription speakers_assigned: {transcription.speakers_assigned}"
        )
        logger.info(f"Transcription num_speakers: {transcription.num_speakers}")

        if transcription.segments:
            speakers_in_segments = set()
            for segment in transcription.segments[:10]:  # Check first 10
                speakers_in_segments.add(segment.get("speaker", "Unknown"))
                logger.info(
                    f"  Segment: {segment['speaker']} - '{segment['text'][:30]}...'"
                )

            logger.info(f"Unique speakers in segments: {speakers_in_segments}")

        # Final diagnosis
        logger.info("\n=== DIAGNOSIS SUMMARY ===")

        if len(speakers) <= 1:
            logger.error("🔴 ROOT CAUSE: PyAnnote detected only 1 speaker")
            logger.error("Possible solutions:")
            logger.error("  1. Try different PyAnnote model (e.g., 2.1 instead of 3.1)")
            logger.error("  2. Check audio quality - may need better recording")
            logger.error("  3. Adjust max_speakers parameter")
            logger.error("  4. Try different audio preprocessing")
            logger.error("  5. Check if speakers have similar voices")
        else:
            logger.info("🟢 Multiple speakers detected successfully")

        # Save diagnostic info to file
        diagnostic_log = f"/tmp/diagnostic_{transcription.session_id}.log"
        with open(diagnostic_log, "w") as f:
            f.write(f"Production Diarization Diagnostic\n")
            f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Audio: {audio_path}\n")
            f.write(f"Duration: {duration:.2f}s\n")
            f.write(f"Speakers Detected: {len(speakers)}\n")
            f.write(f"Speaker List: {speakers}\n")
            f.write(f"Segments Created: {len(speaker_segments)}\n")
            f.write(
                f"Settings: min_duration={min_duration_filter}, max_speakers={settings.max_speakers}\n"
            )

        logger.info(f"Diagnostic log saved to: {diagnostic_log}")

    finally:
        session.close()


if __name__ == "__main__":
    diagnose_production_diarization()
