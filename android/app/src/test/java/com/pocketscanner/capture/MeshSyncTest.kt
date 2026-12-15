package com.pocketscanner.capture

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** Exercises package replacement and failed optimization with disk-backed frames and no live camera. */
class MeshSyncTest {
    @get:Rule
    val files = TemporaryFolder()

    private fun frame(id: Int, x: Float) = PackageFrame(
        id, 160, 120, 140f, 140f, 80f, 60f, 1000f,
        floatArrayOf(1f, 0f, 0f, x, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f),
        ByteArray(160 * 120 * 3),
        ByteBuffer.allocate(160 * 120 * 2).order(ByteOrder.LITTLE_ENDIAN).apply {
            repeat(160 * 120) { putShort(1500) }
        }.array(),
    )

    @Test
    fun openingAnotherScanWithTheSameIdsKeepsTheNewFilesAndPoseOrder() {
        val mesh = MeshSync({ error("No live camera") }, { null }, fullDir = files.newFolder())
        mesh.restore(false) { accept -> accept(frame(8, 1f)) }
        val newer = frame(8, 2f)
        val earlier = frame(3, -1f)
        mesh.restore(false) { accept ->
            accept(newer)
            accept(earlier)
        }
        val training = mesh.exportTraining(files.newFolder())
        assertEquals(listOf(3, 8), training.map { it.id })
        assertArrayEquals(earlier.pose, mesh.oldestPose(), 0f)
        assertArrayEquals(newer.pose, training.last().pose, 0f)
        assertEquals(160 * 120 * 4L, training.last().depth.length())
    }

    @Test
    fun tooFewFramesDoesNotStartInferenceOrChangePoses() {
        val mesh = MeshSync({ error("No live camera") }, { null }, fullDir = files.newFolder())
        val original = frame(5, 1.5f)
        mesh.restore(false) { it(original) }
        val failure = assertThrows(IllegalStateException::class.java) {
            mesh.optimizeRgbd(true, { error("Unexpected asset load") }) { _, _ -> }
        }
        assertEquals("Need at least three full RGB-D frames", failure.message)
        assertArrayEquals(original.pose, mesh.oldestPose(), 0f)
    }
}
