package pt.roundwatch.app

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.json.JSONObject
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
    fun readsTheBlinkerVerdict() {
        val withBlinker = """{"5": {"is_compliant": true, "label": "COMPLIANT_EXIT_2PLUS", "citation": "",
            "blinker": {"result": "not signalled", "moves": [
                {"time_s": 12.5, "kind": "lane change", "direction": "right", "blinker": "signalled"},
                {"time_s": 20.0, "kind": "ring exit", "direction": "right", "blinker": "not signalled"}]}}}"""
        val vehicle = ResultsParser.parse(withBlinker, "{}").single()
        assertEquals(Blinker.NOT_SIGNALLED, vehicle.blinker)
        assertEquals(
            listOf(BlinkerMove(12.5f, false, Blinker.SIGNALLED), BlinkerMove(20f, true, Blinker.NOT_SIGNALLED)),
            vehicle.blinkerMoves,
        )
        assertNull(ResultsParser.parse(compliance, tracks).first().blinker)
    }

    @Test
    fun incompleteTransitIsNotCountedAsCompliant() {
        assertEquals(Verdict.NOT_JUDGED, ResultsParser.parse(compliance, "{}").first().verdict)
    }

    @Test
    fun liveStateReadsLikeTheSample() {
        val roundabout = File("src/main/assets/roundabouts/town03/roundabout.json").readText()
        val state = """{"session": "20261222-101500", "version": 3, "map": "town03", "roundabout": $roundabout,
            "compliance_results": $compliance, "tracks": $tracks,
            "infractions": {"10": {"legal_path": [[0, 0], [1, 1]], "snapshot": true}}}"""
        val session = LiveSessionParser.parse(state)
        assertEquals("live-20261222-101500", session.roundabout.id)
        assertEquals("town03", session.roundabout.map)
        assertEquals(3, session.version)
        assertEquals(listOf(2, 10), session.vehicles.map { it.id })
        assertTrue(session.infractions.getValue(10).hasSnapshot)
    }

    private fun vehicle(id: Int, leg: String, from: Float, to: Float, infraction: Boolean, review: Review? = null) =
        VehicleResult(
            id, "car", if (infraction) "INFRACTION_OUTER_MISUSE" else "COMPLIANT_EXIT_1", !infraction, "", leg, null,
            null, listOf(TrackPoint(Point(0f, 0f), from), TrackPoint(Point(1f, 1f), to)), review,
        )

    @Test
    fun rejectedInfractionsAreLeftOutOfTheStatistics() {
        val roundabout = Roundabout(
            "r", "r", Point(0f, 0f), listOf(Leg("N", 270f), Leg("S", 90f)), emptyList(), emptyList(), emptyList(),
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
    fun everyInfractionInTheSampleHasItsImage() {
        val folders = File("src/main/assets/roundabouts").listFiles()!!
        assertTrue(folders.isNotEmpty())
        for (folder in folders) {
            val read = { name: String -> File(folder, "$name.json").readText() }
            val roundabout = RoundaboutParser.parse(folder.name, JSONObject(read("roundabout")))
            val vehicles = ResultsParser.parse(read("compliance_results"), read("tracks"))
            val infractions = vehicles.filter { it.verdict == Verdict.INFRACTION }.map { it.id }.toSet()
            assertTrue(vehicles.all { it.className.isNotEmpty() && it.path.isNotEmpty() })
            assertTrue(roundabout.lanes.isNotEmpty())
            assertEquals(infractions, RoundaboutParser.parseInfractions(JSONObject(read("infractions"))).keys)
            infractions.forEach { assertTrue(File(folder, "snapshots/$it.jpg").exists()) }
        }
    }
}
