package com.hybridai.router.app

import android.app.Application

class HybridRouterApplication : Application() {

    lateinit var container: AppContainer
        private set

    override fun onCreate() {
        super.onCreate()
        container = AppContainer.create(applicationContext)
        container.start()
    }

    override fun onTerminate() {
        if (::container.isInitialized) {
            val target = container
            Thread({ target.close() }, "hybrid-router-shutdown").start()
        }
        super.onTerminate()
    }
}
