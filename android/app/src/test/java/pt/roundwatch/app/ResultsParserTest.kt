package pt.roundwatch.app

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ResultsParserTest {
    private val compliance = """{
        "10": {"is_compliant": false, "label": "INFRACTION_OUTER_MISUSE", "citation": "Art. 14.º-A",
               "features": {"entry_leg": "E", "exit_leg": "W", "exit_number": 2}},
        "2": {"is_compliant": true, "label": "TRANSIT_INCOMPLETE", "citation": "Art. 14.º-A",
              "features": {"entry_leg": null, "exit_number": null}}}"""
    private val tracks = """{"10": {"class_name": "car", "trajectory_road": [[0, 0, 1.0], [4, 8, 2.0]]}}"""

    @Test
    fun readsVerdictClassAndPathSortedById() {
        val (first, second) = ResultsParser.parse(compliance, tracks)
        assertEquals(2, first.id)
        assertNull(first.exitNumber)
        assertNull(first.entryLeg)
        assertEquals("", first.className)
        assertTrue(first.path.isEmpty())
        assertEquals("car", second.className)
        assertEquals("E", second.entryLeg)
        assertEquals(2, second.exitNumber)
        assertEquals(Verdict.INFRACTION, second.verdict)
        assertEquals(TrackPoint(Point(4f, 8f), 2f), second.path.last())
    }

    @Test
    fun incompleteTransitIsNotCountedAsCompliant() {
        assertEquals(Verdict.NOT_JUDGED, ResultsParser.parse(compliance, "{}").first().verdict)
    }

    @Test
    fun positionIsInterpolatedAndStaysOnTheTrack() {
        val path = ResultsParser.parse(compliance, tracks).last().path
        assertEquals(Point(1f, 2f), positionAt(path, 1.25f))
        assertEquals(Point(0f, 0f), positionAt(path, 0f))
        assertEquals(Point(4f, 8f), positionAt(path, 9f))
        assertNull(positionAt(emptyList(), 1f))
    }

    private fun vehicle(id: Int, leg: String, from: Float, to: Float, infraction: Boolean, review: Review? = null) =
        VehicleResult(
            id, "car", if (infraction) "INFRACTION_OUTER_MISUSE" else "COMPLIANT_EXIT_1", !infraction, "", leg, null,
            null, listOf(TrackPoint(Point(0f, 0f), from), TrackPoint(Point(1f, 1f), to)), review,
        )

    @Test
    fun rejectedInfractionsAreLeftOutOfTheStatistics() {
        val roundabout = Roundabout(
            "r", Point(0f, 0f), listOf(Leg("N", 270f), Leg("S", 90f)), emptyList(), emptyList(), emptyList(),
        )
        val vehicles = listOf(
            vehicle(1, "N", 1f, 20f, true, Review.CONFIRMED),
            vehicle(2, "N", 16f, 30f, true),
            vehicle(3, "N", 17f, 40f, true, Review.REJECTED),
            vehicle(4, "N", 18f, 44f, false),
        )
        assertEquals(listOf(EntryStat("N", 2, 4), EntryStat("S", 0, 0)), infractionsByEntry(roundabout, vehicles))
        assertEquals(TimeStats(15, listOf(1, 1, 0)), infractionsOverTime(vehicles))
        assertEquals(listOf(2), vehicles.filter { it.isToReview }.map { it.id })
    }

    @Test
    fun longRecordingsAreCountedByTheHour() {
        val stats = infractionsOverTime(listOf(vehicle(1, "N", 3700f, 3 * 3600f, true)))
        assertEquals(TimeStats(3600, listOf(0, 1, 0)), stats)
        assertEquals(TimeStats(15, listOf(0)), infractionsOverTime(emptyList()))
    }

    @Test
    fun everyInfractionInTheSampleHasItsClip() {
        val folders = File("src/main/assets/roundabouts").listFiles()!!
        assertTrue(folders.isNotEmpty())
        for (folder in folders) {
            val read = { name: String -> File(folder, "$name.json").readText() }
            val roundabout = RoundaboutParser.parse(folder.name, read("roundabout"))
            val vehicles = ResultsParser.parse(read("compliance_results"), read("tracks"))
            val infractions = vehicles.filter { it.verdict == Verdict.INFRACTION }.map { it.id }.toSet()
            assertTrue(vehicles.all { it.className.isNotEmpty() && it.path.isNotEmpty() })
            assertTrue(roundabout.lanes.isNotEmpty())
            assertEquals(infractions, RoundaboutParser.parseClips(read("clips")).keys)
            infractions.forEach { assertTrue(File("src/main/res/raw/clip_${folder.name}_$it.mp4").exists()) }
        }
    }
}
