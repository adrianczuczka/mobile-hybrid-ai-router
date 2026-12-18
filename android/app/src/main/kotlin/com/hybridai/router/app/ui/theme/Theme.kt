package com.hybridai.router.app.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import com.hybridai.router.app.ui.RoutingBadgeKind

private val LightColors = lightColorScheme(
    primary = Color(0xFF0F4C81),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD6E4FF),
    onPrimaryContainer = Color(0xFF001B3D),
    secondary = Color(0xFF006A60),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFA7F2E6),
    onSecondaryContainer = Color(0xFF00201C),
    tertiary = Color(0xFF6A4FA3),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFEADDFF),
    onTertiaryContainer = Color(0xFF230C5B),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFF8FAFD),
    onBackground = Color(0xFF191C20),
    surface = Color(0xFFF8FAFD),
    onSurface = Color(0xFF191C20),
    surfaceVariant = Color(0xFFE0E6EE),
    onSurfaceVariant = Color(0xFF434851),
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFFA9C7FF),
    onPrimary = Color(0xFF003062),
    primaryContainer = Color(0xFF00468C),
    onPrimaryContainer = Color(0xFFD6E4FF),
    secondary = Color(0xFF53DBCB),
    onSecondary = Color(0xFF003731),
    secondaryContainer = Color(0xFF005048),
    onSecondaryContainer = Color(0xFFA7F2E6),
    tertiary = Color(0xFFD0BCFF),
    onTertiary = Color(0xFF391E72),
    tertiaryContainer = Color(0xFF513789),
    onTertiaryContainer = Color(0xFFEADDFF),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF111418),
    onBackground = Color(0xFFE2E5EC),
    surface = Color(0xFF111418),
    onSurface = Color(0xFFE2E5EC),
    surfaceVariant = Color(0xFF2A3038),
    onSurfaceVariant = Color(0xFFC3C7D0),
)

data class BadgeColors(
    val container: Color,
    val content: Color,
)

@Composable
fun badgeColorsFor(kind: RoutingBadgeKind): BadgeColors {
    val dark = isSystemInDarkTheme()
    return when (kind) {
        RoutingBadgeKind.ROUTING -> BadgeColors(
            container = MaterialTheme.colorScheme.surfaceVariant,
            content = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        RoutingBadgeKind.LOCAL -> if (dark) {
            BadgeColors(Color(0xFF144D36), Color(0xFFA7F3D0))
        } else {
            BadgeColors(Color(0xFFD1FAE5), Color(0xFF065F46))
        }

        RoutingBadgeKind.CLOUD -> if (dark) {
            BadgeColors(Color(0xFF143C6E), Color(0xFFBFDBFE))
        } else {
            BadgeColors(Color(0xFFDBEAFE), Color(0xFF1E3A8A))
        }

        RoutingBadgeKind.CO_GEN_SPLIT -> if (dark) {
            BadgeColors(Color(0xFF1E325C), Color(0xFF5EEAD4))
        } else {
            BadgeColors(Color(0xFFE0E7FF), Color(0xFF115E59))
        }

        RoutingBadgeKind.CASCADED -> if (dark) {
            BadgeColors(Color(0xFF4C2882), Color(0xFFE9D5FF))
        } else {
            BadgeColors(Color(0xFFF3E8FF), Color(0xFF581C87))
        }

        RoutingBadgeKind.USER_DEEPENED -> if (dark) {
            BadgeColors(Color(0xFF1E3A5F), Color(0xFFBAE6FD))
        } else {
            BadgeColors(Color(0xFFE0F2FE), Color(0xFF0C4A6E))
        }

        RoutingBadgeKind.OFFLINE_LOCAL,
        RoutingBadgeKind.LOCAL_FALLBACK,
        -> if (dark) {
            BadgeColors(Color(0xFF5C3D0A), Color(0xFFFDE68A))
        } else {
            BadgeColors(Color(0xFFFEF3C7), Color(0xFF78350F))
        }

        RoutingBadgeKind.PRIVACY_LOCAL -> if (dark) {
            BadgeColors(Color(0xFF134E4A), Color(0xFF99F6E4))
        } else {
            BadgeColors(Color(0xFFCCFBF1), Color(0xFF115E59))
        }

        RoutingBadgeKind.BLOCKED -> BadgeColors(
            container = MaterialTheme.colorScheme.errorContainer,
            content = MaterialTheme.colorScheme.onErrorContainer,
        )

        RoutingBadgeKind.OFFLINE_DRAFT -> if (dark) {
            BadgeColors(Color(0xFF5A3E00), Color(0xFFFFDFA0))
        } else {
            BadgeColors(Color(0xFFFFF1C2), Color(0xFF6B4700))
        }

        RoutingBadgeKind.RECONCILED_SLOTS -> if (dark) {
            BadgeColors(Color(0xFF104D3C), Color(0xFFA7F3D0))
        } else {
            BadgeColors(Color(0xFFD1FAE5), Color(0xFF065F46))
        }

        RoutingBadgeKind.RECONCILED_PREMISE_FLIP -> if (dark) {
            BadgeColors(Color(0xFF5D2148), Color(0xFFFFD6EC))
        } else {
            BadgeColors(Color(0xFFFCE7F3), Color(0xFF831843))
        }
    }
}

@Composable
fun HybridRouterTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    val scheme = if (darkTheme) DarkColors else LightColors
    MaterialTheme(
        colorScheme = scheme,
        content = content,
    )
}
